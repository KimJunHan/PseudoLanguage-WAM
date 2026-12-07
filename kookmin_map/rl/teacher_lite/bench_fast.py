# 교사 고속 디코드 측정: 정적 KV 캐시(StaticCache) + 디코드 1 step 을 CUDA Graph 로 캡처해 매 토큰 replay,
#   layer-18 은닉은 루프 안에서 바로 모은다(2 차 전체 순전파 생략, 저장소 FastEngine '--hidden inloop' 와 같은 생각).
#   선택: --quant int8wo|int4wo (torchao 가중치 전용, 그래프 안에서는 대역폭 한계라 이득이 날 수 있음).
#   충실도: bench_teacher.py bf16 기준(ref_bf16/*.pt: 생성 열·강제 순전파 은닉)과 토큰 일치·은닉 cos.
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=1 .venvs/teacher/bin/python rl/teacher_lite/bench_fast.py [--quant int8wo]
import argparse
import json
import os
import sys
import time

VLA = "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"
sys.path.insert(0, VLA)
import b2d_teacher_shim as SH  # noqa: E402

B = SH.install(2040)
import sft_common as S  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Qwen2VLForConditionalGeneration, StaticCache  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ANS, LAYER = 547, 18

ap = argparse.ArgumentParser()
ap.add_argument("--quant", default="none")
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--out", default="/workspace/sv/rl/teacher_lite/results")
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--compile", action="store_true", help="디코드 step 을 torch.compile(커널 융합) 후 그래프 캡처")
ap.add_argument("--attn", default="custom", choices=["custom", "sdpa"])
ap.add_argument("--layers", type=int, default=0, help=">0 이면 LM 을 앞 N 층만 남김(뒤 층은 생성 품질에 필요 — 진단용)")
a = ap.parse_args()
tag = f"graph_{a.quant}" + ("_compile" if a.compile else "") + ("" if a.attn == "custom" else "_sdpa")
dev = "cuda"

model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
if a.quant == "aoimport":                                # 진단: torchao import 만
    import torchao.quantization  # noqa: F401
if a.quant == "int8late":
    # 학생이 받는 은닉 = layer-18 출력 → 1..18 층은 bf16 그대로(문맥 은닉 비트 동일), 19..28 층·lm_head 만 int8(토큰 선택에만 영향)
    from torchao.quantization import int8_weight_only, quantize_
    for i in range(LAYER, len(model.model.layers)):
        quantize_(model.model.layers[i], int8_weight_only())
    if model.lm_head.weight is model.model.embed_tokens.weight:   # 묶인 임베딩: lm_head 만 따로 떼어 양자화(입력 임베딩은 bf16 유지)
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    quantize_(model.lm_head, int8_weight_only())
if a.quant in ("int8wo", "int4wo"):
    from torchao.quantization import int4_weight_only, int8_weight_only, quantize_
    quantize_(model.model, int8_weight_only() if a.quant == "int8wo" else int4_weight_only(group_size=128))
    if a.quant == "int8wo":
        if model.lm_head.weight is model.model.embed_tokens.weight:
            model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
        quantize_(model.lm_head, int8_weight_only())
# torchao.quantize_ 가 전역 fp32 matmul 정밀도를 'high'(TF32)로 바꾼다 → 양자화 안 한 시각 인코더의 fp32 연산까지 달라짐. 원복.
torch.set_float32_matmul_precision("highest")
vf = model.visual.forward


def vis_fwd(hidden_states, grid_thw):
    sizes = [int(t * h * w) for t, h, w in grid_thw.tolist()]
    return torch.cat([vf(p, grid_thw=g[None]) for p, g in zip(hidden_states.split(sizes), grid_thw)], 0)


model.visual.forward = vis_fwd
proc = S.make_processor(a.model, 200 * 28 * 28)
tok = proc.tokenizer
sys0 = S.system_text({}, "qwen_default")
lm, embed = model.model, model.model.embed_tokens
cfg = model.config
MAXLEN = 3009 + ANS + 8
cache = StaticCache(config=cfg, batch_size=1, max_cache_len=MAXLEN, device=dev, dtype=torch.bfloat16)
# 정적 캐시의 get_seq_length/get_usable_length 는 GPU→CPU 동기화(그래프 캡처 불가). sdpa 디코드에서 kv_seq_len 은 rotary 길이 계산에만
# 쓰이고 mrope 는 position_ids 로 위치를 받으므로 값이 결과에 영향 없음. prefill 은 cache.reset() 직후라 0 이 정답.
cache.get_usable_length = lambda new_seq_length, layer_idx=0: 0
cache.get_seq_length = lambda layer_idx=0: 0

# 그래프 고정 버퍼
tok_buf = torch.zeros(1, 1, dtype=torch.long, device=dev)
cp_buf = torch.zeros(1, dtype=torch.long, device=dev)
pos_buf = torch.zeros(3, 1, 1, dtype=torch.long, device=dev)
H_ans = torch.zeros(ANS + 1, cfg.hidden_size, dtype=torch.bfloat16, device=dev)
step_buf = torch.zeros(1, dtype=torch.long, device=dev)
cap = {}
hook = lm.layers[LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))


mask_buf = torch.full((1, 1, 1, MAXLEN), torch.finfo(torch.bfloat16).min, dtype=torch.bfloat16, device=dev)


from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb  # noqa: E402

NH, NKV, HD = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
NREP = NH // NKV
SCALE = HD ** -0.5
MROPE = cfg.rope_scaling["mrope_section"]


def layer_decode(i, layer, h, pe):
    """디코드 전용 층 계산(쿼리 1 토큰). SDPA(mem-efficient 커널, 층당 ~225 us)·repeat_kv 복사 대신
    GQA 묶음 그대로 행렬곱 2 번 + softmax(fp32). 연산 정의는 Qwen2VLSdpaAttention 과 같다."""
    at = layer.self_attn
    x = layer.input_layernorm(h)
    q = at.q_proj(x).view(1, 1, NH, HD).transpose(1, 2)
    k = at.k_proj(x).view(1, 1, NKV, HD).transpose(1, 2)
    v = at.v_proj(x).view(1, 1, NKV, HD).transpose(1, 2)
    cos, sin = pe
    q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, MROPE)
    K, V = cache.update(k, v, i, {"sin": sin, "cos": cos, "cache_position": cp_buf})   # (1, NKV, MAXLEN, HD)
    qg = q.view(1, NKV, NREP, HD)                                                      # q 머리 j → kv 머리 j // NREP (repeat_kv 와 같은 대응)
    # 점수·가중합은 fp32 로(bf16 점수 반올림은 softmax 를 눈에 띄게 바꿈 — SDPA 커널도 내부 누적은 fp32)
    sc = torch.matmul(qg.float(), K.float().transpose(-1, -2)) * SCALE + mask_buf[0].float()   # (1, NKV, NREP, MAXLEN)
    pr = torch.softmax(sc, -1)
    o = torch.matmul(pr, V.float()).to(V.dtype).reshape(1, 1, NH * HD)
    h = h + at.o_proj(o)
    return h + layer.mlp(layer.post_attention_layernorm(h))


def step_custom():
    h = embed(tok_buf)
    pe = lm.rotary_emb(h, pos_buf)
    for i, layer in enumerate(lm.layers):
        h = layer_decode(i, layer, h, pe)
        if i == LAYER - 1:
            H_ans.index_copy_(0, step_buf, h[0, -1:])
    h = lm.norm(h)
    nxt = model.lm_head(h[:, -1]).argmax(-1)
    tok_buf.copy_(nxt[:, None])
    return nxt


def step():
    """디코드 1 step — Qwen2VLModel.forward 의 디코드 경로와 같은 연산(임베딩 → mrope → 28 층 → norm → lm_head)을
    동기화 없이 직접 부른다. 인과 마스크는 고정 버퍼(replay 전에 갱신)."""
    h = embed(tok_buf)
    pe = lm.rotary_emb(h, pos_buf)
    for layer in lm.layers:
        h = layer(h, attention_mask=mask_buf, position_ids=pos_buf, past_key_value=cache, output_attentions=False,
                  use_cache=True, cache_position=cp_buf, position_embeddings=pe)[0]
    h = lm.norm(h)
    H_ans.index_copy_(0, step_buf, cap["h"][0, -1:])
    nxt = model.lm_head(h[:, -1]).argmax(-1)
    tok_buf.copy_(nxt[:, None])
    return nxt


def prefill(enc):
    cache.reset()
    P = enc["input_ids"].shape[1]
    pos, rd = model.get_rope_index(enc["input_ids"], enc["image_grid_thw"], None, enc["attention_mask"])
    out = model(**enc, position_ids=pos, past_key_values=cache, use_cache=True, return_dict=True)
    H_ctx = cap["h"][0].clone()
    first = out.logits[:, -1].argmax(-1)
    return P, first, H_ctx, rd.to(dev).view(-1)[0]


if a.attn == "custom":
    step = step_custom
if a.compile:
    torch._dynamo.config.cache_size_limit = 64
    step = torch.compile(step, mode="max-autotune-no-cudagraphs", dynamic=False)
graph = None
meta = json.load(open(os.path.join(a.frames, "meta.json")))
rows = []
for k in range(min(a.n, len(meta))):
    d = os.path.join(a.frames, f"{k:03d}")
    imgs = [Image.open(os.path.join(d, f"prev_{c}.jpg")).convert("RGB") for c in CAMS] + \
           [Image.open(os.path.join(d, f"cur_{c}.jpg")).convert("RGB") for c in CAMS]
    text = B.join_prompt(B.build_prompt_parts(4, (0.0, 40.0), (meta[k]["speed"], 0.0, 0.0)))
    prompt = proc.apply_chat_template(S.build_messages(sys0, text, 12), tokenize=False, add_generation_prompt=True)
    torch.cuda.synchronize(); t0 = time.time()
    enc = proc(text=[prompt], images=imgs, return_tensors="pt")
    enc = {kk: vv.to(dev) for kk, vv in enc.items()}
    enc["pixel_values"] = enc["pixel_values"].to(torch.bfloat16)
    torch.cuda.synchronize(); t1 = time.time()
    with torch.no_grad():
        P, first, H_ctx, rd = prefill(enc)
        torch.cuda.synchronize(); t2 = time.time()
        gen = torch.zeros(ANS, dtype=torch.long, device=dev)
        gen[0] = first[0]
        tok_buf.fill_(int(first[0]))
        if graph is None:                                 # 예열·캡처 (첫 프레임만)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    cp_buf.fill_(P); pos_buf.fill_(P + int(rd)); step_buf.fill_(0); mask_buf[..., :P + 1] = 0
                    step()
            torch.cuda.current_stream().wait_stream(s)
            if os.environ.get("PROFILE"):
                from torch.profiler import ProfilerActivity, profile
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    for _ in range(5):
                        step()
                    torch.cuda.synchronize()
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25, max_name_column_width=70), flush=True)
                sys.exit(0)
            if os.environ.get("SYNC_DEBUG"):
                torch.cuda.set_sync_debug_mode("error"); step(); torch.cuda.set_sync_debug_mode(0)
            graph = torch.cuda.CUDAGraph()
            cp_buf.fill_(P); pos_buf.fill_(P + int(rd)); step_buf.fill_(0); mask_buf[..., :P + 1] = 0
            with torch.cuda.graph(graph):
                nxt_static = step()
            # 캡처·예열이 캐시를 건드렸으므로 이 프레임은 prefill 부터 다시
            P, first, H_ctx, rd = prefill(enc)
            gen[0] = first[0]
            tok_buf.fill_(int(first[0]))
            torch.cuda.synchronize(); t2 = time.time()
        rdv = rd.view(1, 1, 1)
        mask_buf.fill_(torch.finfo(torch.bfloat16).min)
        mask_buf[..., :P] = 0
        for j in range(ANS):                              # j 번째 토큰을 넣어 위치 P+j 의 은닉과 다음 토큰
            cp_buf.fill_(P + j)
            torch.add(rdv.expand(3, 1, 1), P + j, out=pos_buf)
            step_buf.fill_(j)
            mask_buf[..., P + j] = 0
            graph.replay()
            if j + 1 < ANS:
                gen[j + 1] = nxt_static[0]
        torch.cuda.synchronize(); t3 = time.time()
    row = dict(k=k, P=P, prep_s=t1 - t0, prefill_s=t2 - t1, decode_s=t3 - t2, total_s=t3 - t0)
    rp = os.path.join(a.out, "ref_bf16", f"{k:03d}.pt")
    if os.path.exists(rp):
        ref = torch.load(rp)
        r_ids = ref["ids"][0, P:]
        row["tok_match"] = float((gen.cpu() == r_ids).float().mean())
        H0 = ref["H"].float()
        H = torch.cat([H_ctx.float().cpu(), H_ans[:ANS].float().cpu()], 0)
        cs = torch.nn.functional.cosine_similarity(H, H0, dim=-1)
        row["cos_ctx"], row["cos_ans"] = float(cs[:P].mean()), float(cs[P:].mean())
        if os.environ.get("COS_DEBUG"):
            bad = (cs[:P] < 0.99).nonzero().view(-1)
            print("ctx<0.99:", len(bad), bad[:20].tolist(), [round(float(cs[i]), 3) for i in bad[:10]], flush=True)
        # 첫 불일치 전까지만(같은 토큰 열일 때) 의 은닉 cos — 순수 수치 차이
        mm = (gen.cpu() != r_ids).nonzero()
        j0 = int(mm[0]) if len(mm) else ANS
        row["first_diff"] = j0
        row["cos_ans_prefix"] = float(cs[P:P + j0].mean()) if j0 > 0 else None
    rows.append(row)
    print(json.dumps(row), flush=True)

st = rows[1:]
summ = dict(variant=tag, P=rows[0]["P"], peak_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            **{kk: round(sum(r[kk] for r in st) / len(st), 3) for kk in ("prep_s", "prefill_s", "decode_s", "total_s")})
summ["tok_per_s"] = round(ANS / summ["decode_s"], 1)
for kk in ("tok_match", "cos_ctx", "cos_ans", "cos_ans_prefix", "first_diff"):
    vals = [r[kk] for r in rows if r.get(kk) is not None]
    if vals:
        summ[kk] = round(sum(vals) / len(vals), 4)
print("SUMMARY", json.dumps(summ), flush=True)
json.dump(dict(summary=summ, rows=rows), open(os.path.join(a.out, f"{tag}.json"), "w"), indent=1)
