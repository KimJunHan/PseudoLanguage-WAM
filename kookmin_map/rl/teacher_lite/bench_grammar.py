# 교사 문법 제약 고속 디코드: 저장소 문법(answer_grammar_b2d, 서버와 같은 적재·검사) + 그래프 디코드 + 강제 토큰 묶음 + 출력층 축소.
#   (1) 강제 토큰 묶음: 다음 자리의 허용 토큰이 1 개면 모델 출력 없이 정해진다 → [현재 토큰 + 이어지는 강제 토큰들] 을 한 번의 다중 토큰
#       순전파로 넣고 마지막 자리 출력만 쓴다(실제 정답에서 547 중 236~402 자리가 강제). 길이 T 덩어리는 2 의 거듭제곱 크기 그래프로 분해.
#   (2) 출력층 축소: lm_head 를 문법이 허용하는 토큰 전체 합집합(≈ 2,111 개) 행만 계산 → 허용 밖 −inf 마스크 후 argmax 와 같은 결과.
#   layer-18 은닉은 각 자리를 넣는 순전파에서 바로 모은다(bench_fast.py 와 같음). 충실도 = HF bf16 기준(ref_bf16, 문법 수용 확인됨)과 비교.
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=1 .venvs/teacher/bin/python rl/teacher_lite/bench_grammar.py [--compile] [--quant int8late]
import argparse
import json
import os
import sys
import time

VLA = "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"
sys.path.insert(0, VLA)
import b2d_teacher_shim as SH  # noqa: E402

B = SH.install(2040)
import answer_grammar_b2d as AGB  # noqa: E402
import sft_common as S  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Qwen2VLForConditionalGeneration, StaticCache  # noqa: E402
from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ANS, LAYER = 547, 18

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--ref", default="/workspace/sv/rl/teacher_lite/results_idle/ref_bf16")
ap.add_argument("--out", default="/workspace/sv/rl/teacher_lite/results")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--compile", action="store_true")
ap.add_argument("--quant", default="none", choices=["none", "int8late"])
ap.add_argument("--no_chunk", action="store_true", help="강제 토큰 묶음 끔(출력층 축소·문법만) — 효과 분리용")
ap.add_argument("--sizes", default="1,2,4,8,16,32,64,128,256")
a = ap.parse_args()
tag = "grammar" + ("_nochunk" if a.no_chunk else "") + ("" if a.quant == "none" else "_" + a.quant) + ("_compile" if a.compile else "")
dev = "cuda"

model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
lm, embed, cfg = model.model, model.model.embed_tokens, model.config
proc = S.make_processor(a.model, 200 * 28 * 28)
tok = proc.tokenizer
G = AGB.load(tok, AGB.MASK_FILE)                       # 서버와 같은 적재(형식·문법 표·토큰 왕복·TRAIN sha256 검사)
sys0 = S.system_text({}, "qwen_default")

# ---- 출력층 축소: 문법이 어느 상태에서든 허용할 수 있는 토큰 합집합 U (자리별 기본 허용 집합의 합)
U = sorted(set().union(*[set(x) for x in G.base]) | {G.fill, G.none})   # 상태 키 'F'(<_>)·'N'(<none>) 강제 토큰 포함
U_t = torch.tensor(U, dtype=torch.long, device=dev)
pos_in_U = {t: i for i, t in enumerate(U)}
W_U = model.lm_head.weight.detach()[U_t].contiguous()   # (|U|, D) bf16 — 묶인 임베딩에서 복사(원본 불변)
print(f"[grammar] {G.info['sha256'][:12]} |U|={len(U)} (vocab {model.lm_head.weight.shape[0]})", flush=True)

if a.quant == "int8late":                               # 19..28 층만 int8(학생이 받는 layer-18 은닉은 bf16 그대로)
    from torchao.quantization import int8_weight_only, quantize_
    for i in range(LAYER, len(lm.layers)):
        quantize_(lm.layers[i], int8_weight_only())
torch.set_float32_matmul_precision("highest")           # torchao 가 바꾼 TF32 원복

vf = model.visual.forward


def vis_fwd(hidden_states, grid_thw):                    # 영상 1 장씩(캐시 생성과 같음)
    sizes = [int(t * h * w) for t, h, w in grid_thw.tolist()]
    return torch.cat([vf(p, grid_thw=g[None]) for p, g in zip(hidden_states.split(sizes), grid_thw)], 0)


model.visual.forward = vis_fwd
MAXLEN = 3009 + ANS + 8
cache = StaticCache(config=cfg, batch_size=1, max_cache_len=MAXLEN, device=dev, dtype=torch.bfloat16)
cache.get_usable_length = lambda new_seq_length, layer_idx=0: 0
cache.get_seq_length = lambda layer_idx=0: 0
cap = {}
hook = lm.layers[LAYER - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))

NH, NKV, HD = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
NREP, SCALE, MROPE = NH // NKV, (cfg.hidden_size // cfg.num_attention_heads) ** -0.5, cfg.rope_scaling["mrope_section"]
NEG = torch.finfo(torch.float32).min
H_ans = torch.zeros(ANS + 256, cfg.hidden_size, dtype=torch.bfloat16, device=dev)
start_buf = torch.zeros(1, dtype=torch.long, device=dev)   # 이 덩어리 첫 자리 j (전 그래프 공유)
klen_buf = torch.zeros(1, dtype=torch.long, device=dev)    # 이 덩어리 앞까지 유효한 KV 길이 = P + j
rd_buf = torch.zeros(1, dtype=torch.long, device=dev)      # mrope 위치 보정(rope_deltas)
ar_max = torch.arange(MAXLEN, device=dev)


class Chunk:
    """길이 T 다중 토큰 디코드 그래프. 입력 tok(T) → layer-18 은닉 H_ans[j:j+T], 마지막 자리 U 로짓."""

    def __init__(self, T):
        self.T = T
        self.tok = torch.zeros(1, T, dtype=torch.long, device=dev)
        self.ar = torch.arange(T, device=dev)
        self.logit = torch.zeros(len(U), dtype=torch.float32, device=dev)
        self.graph = None
        self.fn = torch.compile(self._step, mode="max-autotune-no-cudagraphs", dynamic=False) if a.compile else self._step

    def _layer(self, i, layer, h, pe, cp, mask):
        T, at = self.T, layer.self_attn
        x = layer.input_layernorm(h)
        q = at.q_proj(x).view(1, T, NH, HD).transpose(1, 2)
        k = at.k_proj(x).view(1, T, NKV, HD).transpose(1, 2)
        v = at.v_proj(x).view(1, T, NKV, HD).transpose(1, 2)
        cos, sin = pe
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, MROPE)
        K, V = cache.update(k, v, i, {"sin": sin, "cos": cos, "cache_position": cp})
        qg = q.reshape(1, NKV, NREP * T, HD)                                    # q 머리 h → kv 머리 h // NREP
        sc = torch.matmul(qg.float(), K.float().transpose(-1, -2)) * SCALE       # (1, NKV, NREP*T, MAXLEN)
        sc = sc.view(1, NKV, NREP, T, MAXLEN) + mask
        pr = torch.softmax(sc, -1).view(1, NKV, NREP * T, MAXLEN)
        o = torch.matmul(pr, V.float()).to(V.dtype).view(1, NH, T, HD).transpose(1, 2).reshape(1, T, NH * HD)
        h = h + at.o_proj(o)
        return h + layer.mlp(layer.post_attention_layernorm(h))

    def _step(self):
        cp = klen_buf + self.ar                                                  # 캐시 자리 P+j .. P+j+T-1
        pos = (cp + rd_buf).view(1, 1, self.T).expand(3, 1, self.T)
        # 인과 마스크: 열 c 는 c ≤ 행의 캐시 자리일 때만 허용
        mask = torch.where(ar_max[None, :] <= cp[:, None], 0.0, NEG)            # (T, MAXLEN)
        h = embed(self.tok)
        pe = lm.rotary_emb(h, pos)
        for i, layer in enumerate(lm.layers):
            h = self._layer(i, layer, h, pe, cp, mask)
            if i == LAYER - 1:
                H_ans.index_copy_(0, start_buf + self.ar, h[0])
        hl = lm.norm(h[:, -1])
        self.logit.copy_((hl @ W_U.t()).float()[0])

    def capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self.fn()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.fn()


SIZES = sorted(int(x) for x in a.sizes.split(","))
if a.no_chunk:
    SIZES = [1]
chunks = {}


def run_chunk(toks, j, P):
    """토큰 열 toks(파이썬 리스트, 자리 j 부터)를 2 의 거듭제곱 그래프로 나눠 차례로 넣는다. 마지막 그래프의 U 로짓 반환."""
    o = 0
    last = None
    while o < len(toks):
        T = max(t for t in SIZES if t <= len(toks) - o)
        c = chunks[T]
        c.tok.copy_(torch.tensor(toks[o:o + T], device=dev)[None])   # 작은 H2D(비동기)
        start_buf.fill_(j + o)
        klen_buf.fill_(P + j + o)
        c.graph.replay()
        o += T
        last = c
    return last.logit


def prefill(enc):
    cache.reset()
    pos, rd = model.get_rope_index(enc["input_ids"], enc["image_grid_thw"], None, enc["attention_mask"])
    # Qwen2VL 전체 forward(시각 인코더 포함). 로짓은 쓰지 않는다(첫 자리 'Objects' 는 문법상 강제) → 3009×15 만 어휘 로짓 계산 생략.
    lmh = model.lm_head
    model.lm_head = torch.nn.Identity()
    try:
        out = model(**enc, position_ids=pos, past_key_values=cache, use_cache=True, return_dict=True)
    finally:
        model.lm_head = lmh
    del out
    return enc["input_ids"].shape[1], cap["h"][0].clone(), int(rd.view(-1)[0])


def decode(P, rd):
    """문법 상태를 CPU 에서 따라가며 강제 자리는 모아서, 자유 자리는 U 로짓에서 허용 토큰 argmax."""
    rd_buf.fill_(rd)
    st = G.start()
    gen = []
    al = G.allowed_list(G.key(st))
    if len(al) != 1:
        raise RuntimeError("첫 자리가 강제가 아니다 — prefill 로짓 필요")
    nxt = al[0]
    n_rep = n_free = 0
    j = 0
    while j < ANS:
        toks = [nxt]                                          # 자리 j 에 넣을 토큰(이미 확정)
        G.step(st, nxt)
        gen.append(nxt)
        # 이어지는 강제 자리 모으기
        while len(gen) < ANS and not a.no_chunk:
            al = G.allowed_list(G.key(st))
            if len(al) != 1:
                break
            toks.append(al[0]); G.step(st, al[0]); gen.append(al[0])
        logit = run_chunk(toks, j, P)
        n_rep += 1
        j += len(toks)
        if j >= ANS:
            break
        al = G.allowed_list(G.key(st))
        if len(al) == 1:                                       # no_chunk 모드: 강제여도 그냥 1 토큰씩
            nxt = al[0]
            continue
        idx = KEYIDX.get(G.key(st))
        if idx is None:
            idx = torch.tensor([pos_in_U[t] for t in al], device=dev)
            KEYIDX[G.key(st)] = idx
        nxt = int(idx_to_tok(idx, logit))
        n_free += 1
    return gen, n_rep, n_free


KEYIDX = {}


def idx_to_tok(idx, logit):
    return U_t[idx[logit[idx].argmax()]]


meta = json.load(open(os.path.join(a.frames, "meta.json")))
rows = []
with torch.no_grad():
    t_cap = time.time()
    for T in SIZES:
        chunks[T] = Chunk(T)
    # 그래프 캡처용 임시 상태(아무 프롬프트 길이) — 캡처 뒤 캐시는 prefill 이 reset
    klen_buf.fill_(100); start_buf.fill_(0); rd_buf.fill_(0)
    for T in SIZES:
        chunks[T].capture()
    torch.cuda.synchronize()
    print(f"[capture] {len(SIZES)} graphs {time.time() - t_cap:.1f}s", flush=True)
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
        P, H_ctx, rd = prefill(enc)
        torch.cuda.synchronize(); t2 = time.time()
        gen, n_rep, n_free = decode(P, rd)
        torch.cuda.synchronize(); t3 = time.time()
        ok, bad = G.accepts(gen + [G.end])
        row = dict(k=k, P=P, prep_s=t1 - t0, prefill_s=t2 - t1, decode_s=t3 - t2, total_s=t3 - t0, n_chunks=n_rep, n_free=n_free,
                   grammar_ok=bool(ok))
        rp = os.path.join(a.ref, f"{k:03d}.pt")
        if os.path.exists(rp):
            ref = torch.load(rp, weights_only=False)
            if ref["ids"].shape[1] != P + ANS:
                print(f"[LEN] 기준 길이 {ref['ids'].shape[1]} != P {P} + {ANS}", flush=True)
            r_ids = ref["ids"][0, -ANS:]
            g_t = torch.tensor(gen)
            row["tok_match"] = float((g_t == r_ids).float().mean())
            mm = (g_t != r_ids).nonzero()
            row["first_diff"] = int(mm[0]) if len(mm) else ANS
            H0 = ref["H"].float()
            H = torch.cat([H_ctx.float().cpu(), H_ans[:ANS].float().cpu()], 0)
            cs = torch.nn.functional.cosine_similarity(H, H0, dim=-1)
            row["cos_ctx"], row["cos_ans"] = float(cs[:P].mean()), float(cs[P:].mean())
            j0 = row["first_diff"]
            row["cos_ans_prefix"] = float(cs[P:P + j0].mean()) if j0 > 0 else None
        rows.append(row)
        print(json.dumps(row), flush=True)

st = rows[1:] if len(rows) > 1 else rows
summ = dict(variant=tag, P=rows[0]["P"], peak_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            **{kk: round(sum(r[kk] for r in st) / len(st), 3) for kk in ("prep_s", "prefill_s", "decode_s", "total_s", "n_chunks", "n_free")})
for kk in ("tok_match", "cos_ctx", "cos_ans", "cos_ans_prefix", "first_diff"):
    vals = [r[kk] for r in rows if r.get(kk) is not None]
    if vals:
        summ[kk] = round(sum(vals) / len(vals), 4)
summ["grammar_ok"] = all(r["grammar_ok"] for r in rows)
print("SUMMARY", json.dumps(summ), flush=True)
os.makedirs(a.out, exist_ok=True)
json.dump(dict(summary=summ, rows=rows), open(os.path.join(a.out, f"{tag}.json"), "w"), indent=1)
