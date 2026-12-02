# 수정(2026-11-28): 새 파일 — bench_teacher_fast_b2d_20261127.py 사본(그 파일은 측정 체인이 실행 중이라 편집하지 않음) + --draft K:
#   직전 갱신(같은 clip 키프레임 −5 = 0.5 s 전)의 답 토큰을 초안으로 덩어리 검증(greedy) — 결과 토큰은 초안 없이와 수학적으로 같고 호출 수만 준다.
#   벤치에서는 초안으로 캐시의 직전 키프레임 gen_ids 를 쓴다(폐쇄루프에서는 직전 교사 출력). 아래는 원본 머리말.
# 수정(2026-11-27): 새 파일 — B2D 교사(Qwen2-VL-2B 병합, layer-18) 배치 1 추론 비용 분해 + 가속 변형 속도·충실도 측정.
#   설계·사전 등록: docs/teacher_inference_speedup_20261127.md §0. 기존 서버·빌더(laq_teacher_*_b2d*.py)는 수정하지 않고 import 만 한다.
#   모드
#     --mode ref  : 지금 빌더 OnlineTeacherB2D.infer 와 같은 계산(gen_batch 1, fwd_batch 1)을 단계별 시간과 함께 돈다.
#                   단계: 전처리(CPU 프로세서) / 시각 인코더(12 장) / HF generate(max_new 1 → 프리필, 547 → 전체) / 재순전파 / 후처리.
#                   은닉(7 폴더 이어 붙인 (L,1536) bf16)을 --save_dir 에 저장 → 변형 비교 기준(b1-ref).
#     --mode fast : 직접 쓴 디코더 루프(같은 가중치·같은 연산식). 선택:
#                   --graph      1 토큰 단계를 CUDA Graph 로(정적 KV 버퍼)
#                   --restrict   lm_head 를 문법 허용 후보 행만 계산(argmax 는 허용 집합 안에서 — HF 의 −inf 마스크 뒤 argmax 와 같은 정의)
#                   --jump       허용 후보 1 개(강제) 토큰은 로짓 없이 모아 덩어리로 순전파(jump-forward)
#                   (항상) layer-18 은닉을 생성 중에 잡는다 → 재순전파 없음. 마지막 덩어리는 1..18 층만.
#                   --vis_reuse  직전 6 장 시각 특징을 '이미 계산됨'으로 보고 현재 6 장만 시간에 넣는다(값은 영상별 독립이라 비트 동일)
#                   --quant      none | int4g128(torch._weight_int4pack_mm, tinygemm) | int8fake(채널별 int8 → bf16 역양자화: 충실도 전용, 속도 = bf16)
#                   --prefill_attn sdpa | fa2(flash_attn_func, causal)
#   비교: 캐시(학생 로더 LoadTeacherCacheB2D 가 읽는 텐서)·b1-ref(--ref_dir) 와 폴더별 cos·상대오차, 생성 토큰 일치.
#   사용(GPU 는 사용자 지정 규칙: GPU3/GPU0 여유 메모리 ≥ 필요 + 10 GB 일 때만):
#     CUDA_VISIBLE_DEVICES=3 python tools/teacher_speedup/bench_teacher_fast_b2d_20261127.py --mode ref --n 24 --save_dir D --out ref.json
import argparse, json, os, sys, time
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "bench2drive", "leaderboard", "team_code"))
sys.path.insert(0, REPO)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import torch
import torch.nn.functional as Fn
import laq_teacher_builder_b2d as TB

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["ref", "fast"], required=True)
ap.add_argument("--fold", default="A")
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--out", required=True)
ap.add_argument("--save_dir", default=None, help="ref: 은닉 저장 / fast: 저장(선택)")
ap.add_argument("--ref_dir", default=None, help="fast: b1-ref 은닉 폴더(비교)")
ap.add_argument("--graph", action="store_true")
ap.add_argument("--restrict", action="store_true")
ap.add_argument("--jump", action="store_true")
ap.add_argument("--vis_reuse", action="store_true")
ap.add_argument("--vis_batch", action="store_true", help="영상 배치 묶음 + 마스크 1 회(fast_visual) — 선형층 모양이 달라 비트 동일 아님")
ap.add_argument("--vis_fast", action="store_true", help="시각 인코더: 영상별 경로 그대로, 블록마다 새로 만들던 전부-참 마스크만 1 회 생성·재사용(비트 동일 기대)")
ap.add_argument("--quant", default="none", choices=["none", "int4g128", "int8fake", "int4g128fake"])
ap.add_argument("--prefill_attn", default="sdpa", choices=["sdpa", "fa2"])
ap.add_argument("--load_attn", default="sdpa", choices=["sdpa", "flash_attention_2"])
ap.add_argument("--tag", default="")
ap.add_argument("--draft", type=int, default=0, help="초안 덩어리 크기 K(0 = 끔)")
a = ap.parse_args()

E = TB._mods()
S = sys.modules["sft_common"]
MODEL = os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa")
CACHE = os.path.join(REPO, "data", "bench2drive", "laq_cache")
dev = "cuda"
t0 = time.time()
T = TB.OnlineTeacherB2D(MODEL, a.fold, device=dev, layer=18, dtype="bf16", attn=a.load_attn,
                        cache_root=CACHE if a.load_attn == "sdpa" else "none", gen_batch=1, fwd_batch=1)
load_s = time.time() - t0
model, tok, G = T.model, T.tok, T.grammar
torch.cuda.reset_peak_memory_stats()

# ---------------------------------------------------------------- 표본(사전 등록: val.B, RandomState(0), n 개)
idx = E.read_all_index(__import__("pathlib").Path(CACHE))
items, _, _ = E.assigned(a.fold, str(E.BS.B2D_FOLD_FILE))
pool = [r for p, r in items if p.startswith("val") and r["token"] in idx and idx[r["token"]]["teacher"] == a.fold]
rng = np.random.RandomState(0)
sel = [pool[i] for i in sorted(rng.choice(len(pool), a.n, replace=False))]
from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading_b2d import LoadTeacherCacheB2D
_ld, _c, _k, tl = E.student_loader(CACHE)
LD = LoadTeacherCacheB2D(**dict(tl, hidden_dim=T.D))


def ego_from_raw(es):
    raw = es["raw"]
    return (max(float(raw["ego_vel"][0]), 0.0), float(raw["ego_accel"][0]), 1.0 * float(raw["ego_rot"][2]))


def sample_inputs(r):
    imgs = S.load_images(r, True, "prev_first", 6)
    text, _ = TB.user_text(r["command"]["raw"], np.asarray(r["target_point"], np.float32), ego_from_raw(r["ego_status"]))
    if text != r["prompt"]["user"]:
        text = r["prompt"]["user"]
    return imgs, text


def cache_hidden(r):
    clip, kf = r["token"].rsplit("/", 1)
    return LD(dict(folder=f"v1/{clip}", frame_idx=int(kf), token="o"))["qwen_hidden"].data[0]


def sync():
    torch.cuda.synchronize()
    return time.time()


def encode(imgs, text):
    prompt = T.proc.apply_chat_template(S.build_messages(T.sys0, text, E.N_IMG), tokenize=False, add_generation_prompt=True)
    enc = T.proc(text=[prompt], images=list(imgs), return_tensors="pt", padding=True)
    enc = {k: v.to(dev) for k, v in enc.items()}
    enc["pixel_values"] = enc["pixel_values"].to(T.dt)
    return enc


def assemble(H, ids_prompt, gen, P):
    """H: (P+547, D) layer-18 은닉. _row 와 같은 자르기 → (L, D) bf16 (TEACHER_CACHE_FOLDERS 순서)."""
    ctx_pos, _ = E.LY.context_positions(ids_prompt, T.IMG, T.VEND, T.IMEND, E.CUR_BLOCK)
    assert len(ctx_pos) == T.L_ctx
    info = E.analyse_answer(tok, gen, T.template, G)
    if not info["layout_ok"]:
        raise RuntimeError("layout_bad")
    hs = {"context": H[ctx_pos]}
    for k in E.LY.ANSWER_FOLDERS:
        hs[k] = H[[P + q for q in T.template[k]]]
    return torch.cat([hs[k].to(torch.bfloat16) for k in TB.TEACHER_CACHE_FOLDERS], 0)


def compare(got, ref):
    got, ref = got.float().cpu(), ref.float().cpu()
    o, res = 0, {}
    for k in TB.TEACHER_CACHE_FOLDERS:
        L = T.Ls[k]
        g, r = got[o:o + L], ref[o:o + L]
        cs = Fn.cosine_similarity(g, r, dim=-1)
        res[k] = dict(cos_mean=round(float(cs.mean()), 6), cos_min=round(float(cs.min()), 5),
                      rel=round(float((g - r).norm() / r.norm()), 5))
        o += L
    return res


# ---------------------------------------------------------------- ref: 지금 빌더 경로(배치 1) 단계별
def run_ref(imgs, text):
    tm = {}
    s = sync()
    enc = encode(imgs, text)
    tm["preproc"] = sync() - s
    P = enc["input_ids"].shape[1]
    s = sync()
    with torch.no_grad():
        S.visual_per_image(model, enc["pixel_values"], enc["image_grid_thw"])
    tm["vision_12"] = sync() - s
    from transformers import LogitsProcessorList
    kw = dict(do_sample=False, eos_token_id=[T.IMEND, T.EOT], pad_token_id=T.PAD if hasattr(T, "PAD") else tok.pad_token_id, use_cache=True)
    s = sync()
    with torch.no_grad():
        model.generate(**enc, **kw, min_new_tokens=1, max_new_tokens=1,
                       logits_processor=LogitsProcessorList([E.X.AG.make_logits_processor(G, P, 1)]))
    tm["gen1_vision_prefill"] = sync() - s
    n = E.LY.ANSWER_TOKENS
    s = sync()
    with torch.no_grad():
        out = model.generate(**enc, **kw, min_new_tokens=n, max_new_tokens=n,
                             logits_processor=LogitsProcessorList([E.X.AG.make_logits_processor(G, P, 1)]))
    tm["gen547"] = sync() - s
    gen = out[:, P:]
    full = torch.cat([enc["input_ids"], gen], 1)
    am = torch.ones_like(full)
    s = sync()
    cap = {}
    hk = model.model.layers[17].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
    with torch.no_grad():
        S.lm_forward(model, dict(input_ids=full, attention_mask=am, pixel_values=enc["pixel_values"],
                                 image_grid_thw=enc["image_grid_thw"]), "mrope")
    hk.remove()
    tm["reforward"] = sync() - s
    s = sync()
    hid = assemble(cap["h"][0], full[0, :P].tolist(), gen[0].tolist(), P)
    tm["post"] = sync() - s
    tm["decode_per_tok_ms"] = 1000 * (tm["gen547"] - tm["gen1_vision_prefill"]) / (n - 1)
    tm["total_builder"] = tm["preproc"] + tm["gen547"] + tm["reforward"] + tm["post"]
    return hid, gen[0].tolist(), tm, P


# ---------------------------------------------------------------- fast: 직접 디코더 루프
LM = model.model
NL = len(LM.layers)
D = T.D
NH = LM.layers[0].self_attn.num_heads
NKV = LM.layers[0].self_attn.num_key_value_heads
HD = LM.layers[0].self_attn.head_dim
SEC = model.config.rope_scaling["mrope_section"] * 2
W_HEAD = model.lm_head.weight
ROT = LM.rotary_emb


def _int4_pack(w, gs=128, inner_k_tiles=8):
    w = w.float()
    N, K = w.shape
    tq = w.reshape(-1, gs)
    mx, mn = tq.amax(1, keepdim=True), tq.amin(1, keepdim=True)
    sc = (mx - mn).clamp(min=1e-6) / 15
    zr = mn + sc * 8
    q = tq.sub(mn).div(sc).round().clamp_(0, 15).to(torch.int32).reshape(N, K)
    sz = torch.cat([sc.reshape(N, -1, 1), zr.reshape(N, -1, 1)], 2).transpose(0, 1).contiguous().to(torch.bfloat16)
    deq = ((q.reshape(-1, gs).float() - 8) * sc + zr).reshape(N, K).to(torch.bfloat16)
    packed = torch._convert_weight_to_int4pack((q[:, ::2] << 4 | q[:, 1::2]).to(torch.uint8), inner_k_tiles)
    return packed, sz, deq


class QLin4(torch.nn.Module):
    def __init__(self, lin):
        super().__init__()
        self.packed, self.sz, deq = _int4_pack(lin.weight.data)
        self.bias = lin.bias
        self.out_f = lin.weight.shape[0]
        x = torch.randn(3, lin.weight.shape[1], device=dev, dtype=torch.bfloat16)
        err = (torch._weight_int4pack_mm(x, self.packed, 128, self.sz).float() - (x @ deq.T).float()).abs().max()
        if not float(err) < 0.05 * float((x @ deq.T).abs().max()) + 1e-2:
            raise RuntimeError(f"int4 커널 검사 실패 {float(err)}")

    def forward(self, x):
        sh = x.shape
        y = torch._weight_int4pack_mm(x.reshape(-1, sh[-1]).contiguous(), self.packed, 128, self.sz).reshape(*sh[:-1], self.out_f)
        return y + self.bias if self.bias is not None else y


def apply_quant(kind):
    names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    for L in LM.layers:
        for nm in names:
            par, ch = nm.split(".")
            lin = getattr(getattr(L, par), ch)
            if kind == "int8fake":
                w = lin.weight.data.float()
                s = w.abs().amax(1, keepdim=True).clamp(min=1e-8) / 127
                lin.weight.data.copy_(((w / s).round().clamp(-127, 127) * s).to(lin.weight.dtype))
            elif kind == "int4g128fake":
                _, _, deq = _int4_pack(lin.weight.data)
                lin.weight.data.copy_(deq)
            elif kind == "int4g128":
                setattr(getattr(L, par), ch, QLin4(lin))
    torch.cuda.empty_cache()


def rot_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), -1)


def rope_tables(pos3):
    dummy = torch.zeros(1, dtype=T.dt, device=dev)
    cos, sin = ROT(dummy, pos3)                       # (3,1,L,HD)
    cos = torch.cat([m[i % 3] for i, m in enumerate(cos.split(SEC, -1))], -1)   # (1,L,HD)
    sin = torch.cat([m[i % 3] for i, m in enumerate(sin.split(SEC, -1))], -1)
    return cos[0], sin[0]                             # (L,HD)


class Buffers:
    def __init__(self, Lmax):
        self.Lmax = Lmax
        self.K = torch.zeros(NL, 1, NKV, Lmax, HD, dtype=T.dt, device=dev)
        self.V = torch.zeros_like(self.K)
        self.cos = torch.zeros(Lmax, HD, dtype=T.dt, device=dev)
        self.sin = torch.zeros_like(self.cos)
        self.H18 = torch.zeros(Lmax, D, dtype=T.dt, device=dev)
        self.ar = torch.arange(Lmax, device=dev)


def layers_fwd(B, h, s, n, n_layers=NL, attn="sdpa", pos_t=None):
    """h (1,n,D) 입력 임베딩, 버퍼 위치 [s, s+n). pos_t 가 주어지면(그래프 단계, n=1) 위치를 텐서로 쓴다."""
    if pos_t is None:
        pidx = torch.arange(s, s + n, device=dev)
    else:
        pidx = pos_t
    cos = B.cos.index_select(0, pidx)[None, None]     # (1,1,n,HD)
    sin = B.sin.index_select(0, pidx)[None, None]
    if pos_t is not None:
        mask = torch.where(B.ar <= pos_t, 0.0, float("-inf")).to(T.dt)[None, None, None]     # (1,1,1,Lmax)
    elif s > 0:
        kk = torch.arange(s + n, device=dev)
        mask = torch.where(kk[None] <= pidx[:, None], 0.0, float("-inf")).to(T.dt)[None, None]
    for l in range(n_layers):
        L = LM.layers[l]
        A = L.self_attn
        r = h
        x = L.input_layernorm(h)
        q = A.q_proj(x).view(1, n, NH, HD).transpose(1, 2)
        k = A.k_proj(x).view(1, n, NKV, HD).transpose(1, 2)
        v = A.v_proj(x).view(1, n, NKV, HD).transpose(1, 2)
        q = q * cos + rot_half(q) * sin
        k = k * cos + rot_half(k) * sin
        B.K[l].index_copy_(2, pidx, k)
        B.V[l].index_copy_(2, pidx, v)
        if pos_t is not None:
            o = Fn.scaled_dot_product_attention(q, B.K[l], B.V[l], attn_mask=mask, enable_gqa=True)
        elif s == 0:
            if attn == "fa2":
                from flash_attn import flash_attn_func
                o = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=True).transpose(1, 2)
            else:
                o = Fn.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            o = Fn.scaled_dot_product_attention(q, B.K[l][:, :, :s + n], B.V[l][:, :, :s + n], attn_mask=mask, enable_gqa=True)
        o = o.transpose(1, 2).reshape(1, n, NH * HD)
        h = r + A.o_proj(o)
        r = h
        h = r + L.mlp(L.post_attention_layernorm(h))
        if l == T.layer - 1:
            B.H18.index_copy_(0, pidx, h[0])
    return h


class GraphStep:
    def __init__(self, B):
        self.B = B
        self.x = torch.zeros(1, 1, D, dtype=T.dt, device=dev)
        self.pos = torch.full((1,), B.Lmax - 1, dtype=torch.long, device=dev)
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st), torch.no_grad():
            for _ in range(3):
                self._body()
        torch.cuda.current_stream().wait_stream(st)
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g), torch.no_grad():
            self.out = self._body()

    def _body(self):
        h = layers_fwd(self.B, self.x, None, 1, pos_t=self.pos)
        return LM.norm(h[:, -1])

    def __call__(self, emb, p):
        self.x.copy_(emb)
        self.pos.fill_(p)
        self.g.replay()
        return self.out


SUBW = {}


def head_logits(hn, key):
    lst = G.allowed_list(key)
    kk = tuple(lst)
    if a.restrict:
        if kk not in SUBW:
            it = torch.tensor(lst, device=dev)
            SUBW[kk] = (it, W_HEAD.index_select(0, it).contiguous())
        it, w = SUBW[kk]
        j = int(torch.argmax(Fn.linear(hn, w).float(), -1))
        return lst[j]
    lg = model.lm_head(hn).float()
    m = torch.full_like(lg, float("-inf"))
    m[..., kk] = 0
    return int(torch.argmax(lg + m, -1))


VIS_MASK = {}


def fast_visual(pv, grid):
    """HF Qwen2VisionTransformer.forward 를 영상 1 장씩(지금 경로와 같은 모양) 돌리되, 블록마다 파이썬 루프로 새로 만들던
    블록 대각 bool 마스크(영상 1 장이면 전부 참, cu_seqlens 색인 → 블록당 GPU 동기화)를 한 번만 만들어 재사용한다.
    SDPA 에 같은 모양·같은 dtype 마스크를 넘기므로 같은 커널이 골라진다(비트 동일 기대 — 측정으로 확인).
    --vis_batch 면 영상을 배치 차원으로 묶는다(선형층 모양이 달라져 비트 동일 아님 — 시각 인코더 bf16 증폭 민감도 측정용)."""
    V = model.visual
    if not bool((grid == grid[:1]).all()):
        raise RuntimeError("영상 grid 가 서로 다르다")
    n = grid.shape[0]
    Lp = int(grid[0].prod())
    rpe = V.rot_pos_emb(grid[:1])
    cos = rpe.cos().unsqueeze(1).repeat(1, 1, 2).float()
    sin = rpe.sin().unsqueeze(1).repeat(1, 1, 2).float()
    if Lp not in VIS_MASK:
        VIS_MASK[Lp] = torch.ones(1, Lp, Lp, dtype=torch.bool, device=dev)
    mask = VIS_MASK[Lp]
    pv = pv.type(V.get_dtype())
    groups = [pv]
    outs = []
    for x0 in groups:
        m = x0.shape[0] // Lp
        h = V.patch_embed(x0)
        for blk in V.blocks:
            A = blk.attn
            x = blk.norm1(h)
            q, k, v = A.qkv(x).reshape(m, Lp, 3, A.num_heads, -1).unbind(2)
            q = ((q.float() * cos) + (rot_half(q.float()) * sin)).to(h.dtype)
            k = ((k.float() * cos) + (rot_half(k.float()) * sin)).to(h.dtype)
            o = Fn.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), mask)
            h = h + A.proj(o.transpose(1, 2).reshape(m * Lp, -1))
            h = h + blk.mlp(blk.norm2(h))
        outs.append(V.merger(h))
    return torch.cat(outs, 0)


def _patch_vision_mask():
    """VisionSdpaAttention.forward 사본: 계산은 한 줄도 바꾸지 않고, 영상 1 장(len(cu_seqlens)==2)일 때만 전부 참 마스크를
    (1,seq,seq) 모양으로 한 번 만들어 재사용한다(원본은 블록마다 zeros + cu_seqlens 색인 루프 → 블록당 동기화 2 회).
    값·모양·dtype 이 원본 마스크와 같으므로 결과는 비트 동일이어야 한다(측정으로 확인)."""
    import transformers.models.qwen2_vl.modeling_qwen2_vl as QM
    orig = QM.VisionSdpaAttention.forward

    def fwd(self, hidden_states, cu_seqlens, rotary_pos_emb=None):
        if len(cu_seqlens) != 2:
            return orig(self, hidden_states, cu_seqlens, rotary_pos_emb)
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q = QM.apply_rotary_pos_emb_vision(q.unsqueeze(0), rotary_pos_emb).squeeze(0)
        k = QM.apply_rotary_pos_emb_vision(k.unsqueeze(0), rotary_pos_emb).squeeze(0)
        if seq_length not in VIS_MASK:
            VIS_MASK[seq_length] = torch.ones([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
        attention_mask = VIS_MASK[seq_length]
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        o = Fn.scaled_dot_product_attention(q, k, v, attention_mask, dropout_p=0.0)
        return self.proj(o.transpose(0, 1).reshape(seq_length, -1))
    QM.VisionSdpaAttention.forward = fwd


def visual(pv, grid):
    if a.vis_batch:
        return fast_visual(pv, grid)
    return S.visual_per_image(model, pv, grid)


if a.vis_fast and not a.vis_batch:
    _patch_vision_mask()


VIS_CACHE = {}
STATE = {}


def run_fast(imgs, text):
    tm = {}
    s = sync()
    enc = encode(imgs, text)
    tm["preproc"] = sync() - s
    ids = enc["input_ids"]
    P = ids.shape[1]
    nA = E.LY.ANSWER_TOKENS
    Lmax = P + nA
    if "B" not in STATE:
        STATE["B"] = Buffers(Lmax)
        if a.graph:
            STATE["g"] = GraphStep(STATE["B"])
    B = STATE["B"]
    if B.Lmax != Lmax:
        raise RuntimeError(f"프롬프트 길이 {P} 가 첫 표본과 다르다")
    g = enc["image_grid_thw"]
    per = [int(x * y * z) for x, y, z in g.tolist()]
    pv = enc["pixel_values"]
    with torch.no_grad():
        if a.vis_reuse:   # 직전 6 장 = 지난 갱신 때의 현재 6 장(이미 계산) — 시간 밖에서 미리 계산
            prev = visual(pv[:sum(per[:6])], g[:6])
        s = sync()
        if a.vis_reuse:
            cur = visual(pv[sum(per[:6]):], g[6:])
            feats = torch.cat([prev, cur], 0)
        else:
            feats = visual(pv, g)
        tm["vision"] = sync() - s
        s = sync()
        emb = S.embed_inputs(model, ids, image_feats=feats)
        full_ph = torch.cat([ids, torch.zeros(1, nA, dtype=ids.dtype, device=dev)], 1)
        pos3, _ = model.get_rope_index(full_ph, g, None, torch.ones_like(full_ph))
        c, si = rope_tables(pos3)
        B.cos.copy_(c)
        B.sin.copy_(si)
        h = layers_fwd(B, emb, 0, P, attn=a.prefill_attn)
        hn = LM.norm(h[:, -1])
        tm["prefill"] = sync() - s
        s = sync()
        st = G.start()
        gen, pending = [], []
        n_calls = n_graph = 0
        DR = STATE.get("draft") if a.draft else None
        t = 0
        while t < nA:
            key = G.key(st)
            lst = G.allowed_list(key)
            if len(lst) == 1:
                tk = lst[0]
            elif DR is None or not pending:
                if pending:
                    p0 = P + len(gen) - len(pending)
                    for j in range(0, len(pending), 1 if not a.jump else len(pending)):
                        chunk = pending[j:j + (1 if not a.jump else len(pending))]
                        e = LM.embed_tokens(torch.tensor([chunk], device=dev))
                        if len(chunk) == 1 and a.graph:
                            hn = STATE["g"](e, p0 + j)
                            n_graph += 1
                        else:
                            hn = LM.norm(layers_fwd(B, e, p0 + j, len(chunk))[:, -1])
                        n_calls += 1
                    pending = []
                tk = head_logits(hn, key)
            else:
                # 초안 검증: 미입력 토큰 + 초안 d[t..t+nd-1] 을 한 번에 넣고, 행 r 이 위치 t+r 을 예측한다.
                nd = min(a.draft - 1, nA - t - 1)
                feed = pending + list(DR[t:t + nd])
                p0 = P + t - len(pending)
                e = LM.embed_tokens(torch.tensor([feed], device=dev))
                rows = LM.norm(layers_fwd(B, e, p0, len(feed))[0, len(pending) - 1:])
                n_calls += 1
                pending = []
                for r in range(nd + 1):
                    if r > 0:
                        key = G.key(st)
                        lst = G.allowed_list(key)
                    tk = lst[0] if len(lst) == 1 else head_logits(rows[r:r + 1], key)
                    G.step(st, tk)
                    gen.append(tk)
                    t += 1
                    if r < nd and tk == DR[t - 1]:
                        continue          # 넣은 초안 토큰이 맞음 → 다음 행 유효(KV·H18 도 유효)
                    pending = [tk]        # 불일치 또는 마지막 행: 이 토큰은 아직 안 넣음(뒤 버퍼 위치는 다시 쓰인다)
                    break
                continue
            G.step(st, tk)
            gen.append(tk)
            pending.append(tk)
            t += 1
        # 남은 토큰(마지막 자유 위치 뒤): 은닉만 필요 → 1..18 층
        p0 = P + len(gen) - len(pending)
        e = LM.embed_tokens(torch.tensor([pending], device=dev))
        layers_fwd(B, e, p0, len(pending), n_layers=T.layer)
        n_calls += 1
        tm["decode"] = sync() - s
        s = sync()
        hid = assemble(B.H18, ids[0].tolist(), gen, P)
        tm["post"] = sync() - s
    tm["n_calls"], tm["n_graph"] = n_calls, n_graph
    tm["decode_per_call_ms"] = 1000 * tm["decode"] / n_calls
    tm["total"] = tm["preproc"] + tm["vision"] + tm["prefill"] + tm["decode"] + tm["post"]
    tm["total_gpu"] = tm["vision"] + tm["prefill"] + tm["decode"]
    return hid, gen, tm, P


# 비 jump 모드: 자유 위치마다 쌓인 pending 을 1 개씩 넣는다(위 루프의 덩어리 크기 1) = 강제 토큰도 한 단계씩.
if a.mode == "fast" and a.quant != "none":
    apply_quant(a.quant)

recs = []
for i, r in enumerate([sel[0]] + sel):    # 첫 표본 1 회 예열(기록 안 함)
    imgs, text = sample_inputs(r)
    if a.mode == "ref":
        hid, gen, tm, P = run_ref(imgs, text)
    else:
        clip, kf = r["token"].rsplit("/", 1)
        prevt = f"{clip}/{int(kf) - 5:05d}"
        STATE["draft"] = idx[prevt]["gen_ids"] if (a.draft and prevt in idx) else None
        hid, gen, tm, P = run_fast(imgs, text)
        tm["draft_used"] = int(STATE["draft"] is not None)
    if i == 0:
        continue
    cg = idx[r["token"]]["gen_ids"]
    ref = cache_hidden(r)
    rec = dict(token=r["token"], P=P, time={k: (round(v, 4) if isinstance(v, float) else v) for k, v in tm.items()},
               same_tok_cache=sum(int(x == y) for x, y in zip(gen, cg)),
               first_diff_cache=next((j for j, (x, y) in enumerate(zip(gen, cg)) if x != y), None),
               vs_cache=compare(hid, ref))
    if a.save_dir:
        os.makedirs(a.save_dir, exist_ok=True)
        torch.save(dict(hid=hid.cpu(), gen=gen), os.path.join(a.save_dir, r["token"].replace("/", "__") + ".pt"))
    if a.ref_dir:
        rr = torch.load(os.path.join(a.ref_dir, r["token"].replace("/", "__") + ".pt"), weights_only=True)
        rec["same_tok_b1ref"] = sum(int(x == y) for x, y in zip(gen, rr["gen"]))
        rec["vs_b1ref"] = compare(hid, rr["hid"])
    recs.append(rec)
    print(json.dumps(dict(i=i, tok=rec["same_tok_cache"], b1=rec.get("same_tok_b1ref"), t=rec["time"],
                          ctx=rec["vs_cache"]["context"]["cos_mean"], act=rec["vs_cache"]["action"]["cos_mean"])), flush=True)


def agg(path):
    vals = [path(r) for r in recs]
    return dict(mean=round(float(np.mean(vals)), 5), min=round(float(np.min(vals)), 5), median=round(float(np.median(vals)), 5))


summary = dict(mode=a.mode, tag=a.tag, args=vars(a), load_s=round(load_s, 1), n=len(recs),
               peak_alloc_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
               peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2),
               time_median={k: round(float(np.median([r["time"][k] for r in recs])), 4) for k in recs[0]["time"]},
               same_tok_cache=agg(lambda r: r["same_tok_cache"]),
               vs_cache={k: dict(cos_mean=agg(lambda r: r["vs_cache"][k]["cos_mean"]), rel=agg(lambda r: r["vs_cache"][k]["rel"]))
                         for k in TB.TEACHER_CACHE_FOLDERS})
if a.ref_dir:
    summary["same_tok_b1ref"] = agg(lambda r: r["same_tok_b1ref"])
    summary["vs_b1ref"] = {k: dict(cos_mean=agg(lambda r: r["vs_b1ref"][k]["cos_mean"]), rel=agg(lambda r: r["vs_b1ref"][k]["rel"]))
                           for k in TB.TEACHER_CACHE_FOLDERS}
json.dump(dict(summary=summary, records=recs), open(a.out, "w"), indent=1, ensure_ascii=False)
print("SUMMARY", json.dumps(summary, ensure_ascii=False), flush=True)
