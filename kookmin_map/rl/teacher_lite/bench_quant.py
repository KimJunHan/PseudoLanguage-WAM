# 교사 문맥 경로(v4H 기하, 18 층) 학습 없는 양자화·가지치기 시간·충실도 — 기준 = 같은 엔진 bf16(재사용 경로: 직전 프레임 영상 캐시).
#   변형(쉼표로 여러 개, 순서대로 같은 모델에 누적 적용하지 않고 매번 새로 적재):
#     base            bf16 그대로
#     lm8             언어 모델 18 층 선형층 W8A8(int8 동적 활성 + int8 가중치, torchao, SmoothQuant 계열 per-token/per-channel)
#     vis8            시각 인코더 32 블록 선형층 W8A8
#     lmw8            언어 모델 int8 가중치만(W8A16)
#     lmskipN         언어 모델 1..17 층 중 블록 영향도(BI = 1 - cos(입력, 출력), ShortGPT) 낮은 N 개 층 건너뜀(보정 프레임 0 으로 선택)
#     visskipN        시각 인코더 블록 중 BI 낮은 N 개 건너뜀
#     조합은 '+' 로: lm8+vis8, lm8+vis8+lmskip2
#   충실도: 문맥 은닉(18 층, 원래 길이)의 토큰별 cos — 전체·텍스트·영상, 최소값. 프레임 1..n-1 평균(0 은 보정·예열).
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=1 .venvs/teacher/bin/python rl/teacher_lite/bench_quant.py --variants base,lm8,vis8,lm8+vis8
import argparse
import json
import os
import sys
import time

VLA = "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"
sys.path.insert(0, VLA); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_teacher_shim as SH  # noqa: E402
B = SH.install(2040)
import sft_common as S  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Qwen2VLForConditionalGeneration  # noqa: E402
from context_engine import ContextEngine  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--out", default="/workspace/sv/rl/teacher_lite/results_ctx")
ap.add_argument("--geom", default="v4h:6")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--layer", type=int, default=18)
ap.add_argument("--variants", default="base,lm8,vis8,lm8+vis8,lmw8,lmskip2,visskip4")
ap.add_argument("--compile", action="store_true", help="양자화 선형층을 torch.compile(양자화·역양자화 융합)")
ap.add_argument("--tag", default="")
a = ap.parse_args()
geom, nimg = a.geom.split(":"); nimg = int(nimg)
h = nimg // 2
sys0 = S.system_text({}, "qwen_default")
meta = json.load(open(os.path.join(a.frames, "meta.json")))
proc = S.make_processor(a.model, 200 * 28 * 28 if geom == "v2" else 448 * 896)
gpu = torch.cuda.get_device_name(0)


def frames(k):
    d = os.path.join(a.frames, f"{k:03d}")
    prev = [Image.open(os.path.join(d, f"prev_{c}.jpg")).convert("RGB") for c in CAMS]
    cur = [Image.open(os.path.join(d, f"cur_{c}.jpg")).convert("RGB") for c in CAMS]
    if geom == "v4h":
        prev, cur = [im.resize((896, 448)) for im in prev], [im.resize((896, 448)) for im in cur]
    text = B.join_prompt(B.build_prompt_parts(4, (0.0, 40.0), (meta[k]["speed"], 0.0, 0.0)))
    prompt = proc.apply_chat_template(S.build_messages(sys0, text, nimg), tokenize=False, add_generation_prompt=True)
    return prev[:h] + cur[:h], prev[:h], prompt


FR = [frames(k) for k in range(min(a.n, len(meta)))]


def load(dtype=torch.bfloat16):
    torch.set_float32_matmul_precision("highest")
    m = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=dtype, attn_implementation="sdpa").eval()
    del m.model.layers[a.layer:]
    return m.to("cuda")


class _Skip(torch.nn.Module):
    """건너뛴 층: 입력을 그대로 돌려준다(디코더 층은 튜플, 시각 블록은 텐서를 돌려주는 호출 규약 유지)."""

    def __init__(self, tuple_out):
        super().__init__()
        self.tuple_out = tuple_out

    def forward(self, hidden_states, *args, **kw):
        return (hidden_states,) if self.tuple_out else hidden_states


@torch.no_grad()
def block_influence(E, mods, k=0):
    """ShortGPT 블록 영향도: 보정 프레임 k 로 각 블록 1 - mean cos(입력, 출력)."""
    bi = {}
    hooks = []
    for i, mod in enumerate(mods):
        def f(m, args, kwargs, out, i=i):
            x = args[0] if args else kwargs["hidden_states"]
            y = out[0] if isinstance(out, tuple) else out
            bi[i] = float(1 - F.cosine_similarity(x.float().reshape(-1, x.shape[-1]), y.float().reshape(-1, y.shape[-1]), dim=-1).mean())
        hooks.append(mod.register_forward_hook(f, with_kwargs=True))
    vg, E.vis_graph, vb, E.vis_batch = E.vis_graph, False, E.vis_batch, False
    imgs, _, prompt = FR[k]
    E.vcache.clear()
    E.run(imgs, prompt, reuse=False)
    E.vis_graph, E.vis_batch = vg, vb
    E.vcache.clear()
    for hk in hooks:
        hk.remove()
    return bi


@torch.no_grad()
def vis_act_absmax(E, m, k=0):
    """보정: 프레임 k 의 영상 전부(이전·현재)를 원래 시각 경로로 통과시키며 블록별 qkv·proj·fc1·fc2 입력의 채널별 |x| 최대."""
    amax, hooks = {}, []
    for bi, blk in enumerate(m.visual.blocks):
        for nm, mod in (("qkv", blk.attn.qkv), ("proj", blk.attn.proj), ("fc1", blk.mlp.fc1), ("fc2", blk.mlp.fc2)):
            def f(mod_, args, out, key=(bi, nm)):
                x = args[0].detach().abs().reshape(-1, args[0].shape[-1]).amax(0).float()
                amax[key] = torch.maximum(amax[key], x) if key in amax else x
            hooks.append(mod.register_forward_hook(f))
    vg, E.vis_graph, vb, E.vis_batch = E.vis_graph, False, E.vis_batch, False
    imgs, prev, prompt = FR[k]
    E.vcache.clear(); E.vision(imgs, reuse=False)
    E.vis_graph, E.vis_batch = vg, vb
    E.vcache.clear()
    for hk in hooks:
        hk.remove()
    return amax


def apply(m, E, variant):
    from torchao.quantization import quantize_, int8_dynamic_activation_int8_weight, int8_weight_only
    info = {}
    for part in variant.split("+"):
        if part in ("base", "fp32"):
            continue
        if part.startswith("lm8") or part == "lmw8":
            # lm8 = 18 층 전부, lm8x0-1 = 0·1 층 제외, lm8nd = down_proj 제외(활성 외곽값이 큰 입력), lm8nd0-1 = 0·1 층 down_proj 만 제외
            cfg = int8_dynamic_activation_int8_weight() if part != "lmw8" else int8_weight_only()
            excl_layers, nd_layers = set(), set()
            if part.startswith("lm8x"):
                lo, hi = part[4:].split("-"); excl_layers = set(range(int(lo), int(hi) + 1))
            elif part == "lm8nd":
                nd_layers = set(range(len(m.model.layers)))
            elif part.startswith("lm8nd"):
                lo, hi = part[5:].split("-"); nd_layers = set(range(int(lo), int(hi) + 1))
            for li, L in enumerate(m.model.layers):
                if li in excl_layers:
                    continue
                if li in nd_layers:
                    quantize_(L, cfg, filter_fn=lambda mod, fqn: isinstance(mod, torch.nn.Linear) and "down_proj" not in fqn)
                else:
                    quantize_(L, cfg)
            info["lm8"] = dict(excl=sorted(excl_layers), no_down=sorted(nd_layers))
        elif part.startswith("vis8sq"):
            # SmoothQuant(학습 없음): 보정 프레임 0 의 입력 채널 최대값으로 s = max|X|^α / max|W|^(1-α) 를 구해 활성 외곽값을 가중치로 옮긴다.
            #   qkv 입력 = norm1 출력 → norm1.weight·bias 를 s 로 나누고 qkv.weight 열에 s 를 곱함(정확히 같은 함수)
            #   fc1 입력 = norm2 출력 → norm2 에 같은 방식
            #   proj 입력 = 주의 출력 = softmax·V → V 출력 채널(qkv 의 V 행·편향)을 s 로 나누고 proj.weight 열에 s 를 곱함(주의 가중치는 채널을 섞지 않음)
            #   fc2(GELU 뒤)는 접을 곳이 없어 bf16 유지('f' 접미사면 fc2 도 W8A8, 외곽값 그대로)
            #   vis8sq50 = α 0.5, vis8sq80f = α 0.8 + fc2 양자화
            tag = part[6:]
            with_fc2 = tag.endswith("f")
            alpha = int(tag.rstrip("f")) / 100.0
            amax = vis_act_absmax(E, m)
            D = m.visual.blocks[0].attn.qkv.in_features
            for bi, blk in enumerate(m.visual.blocks):
                def sc(xmax, w):                                   # w (out, in) → 입력 채널별 s
                    wmax = w.abs().amax(0).float().clamp(min=1e-5)
                    return (xmax.clamp(min=1e-5) ** alpha / wmax ** (1 - alpha)).clamp(min=1e-5)
                with torch.no_grad():
                    s1 = sc(amax[(bi, "qkv")], blk.attn.qkv.weight)
                    blk.norm1.weight.div_(s1.to(blk.norm1.weight.dtype)); blk.norm1.bias.div_(s1.to(blk.norm1.bias.dtype))
                    blk.attn.qkv.weight.mul_(s1.to(blk.attn.qkv.weight.dtype)[None])
                    s2 = sc(amax[(bi, "fc1")], blk.mlp.fc1.weight)
                    blk.norm2.weight.div_(s2.to(blk.norm2.weight.dtype)); blk.norm2.bias.div_(s2.to(blk.norm2.bias.dtype))
                    blk.mlp.fc1.weight.mul_(s2.to(blk.mlp.fc1.weight.dtype)[None])
                    s3 = sc(amax[(bi, "proj")], blk.attn.proj.weight)
                    blk.attn.qkv.weight[2 * D:].div_(s3.to(blk.attn.qkv.weight.dtype)[:, None])
                    blk.attn.qkv.bias[2 * D:].div_(s3.to(blk.attn.qkv.bias.dtype))
                    blk.attn.proj.weight.mul_(s3.to(blk.attn.proj.weight.dtype)[None])
                names = ("qkv", "proj", "fc1", "fc2") if with_fc2 else ("qkv", "proj", "fc1")
                quantize_(blk, int8_dynamic_activation_int8_weight(),
                          filter_fn=lambda mod, fqn, names=names: isinstance(mod, torch.nn.Linear) and fqn.split(".")[-1] in names)
            E.vis_compile = True
            info["vis_sq"] = dict(alpha=alpha, fc2=with_fc2)
        elif part == "viscomp":                                  # 대조: 양자화 없이 시각 경로 컴파일만
            E.vis_compile = True
        elif part in ("vis8", "vis8mlp"):
            # vis8 = 블록의 qkv·proj·mlp 전부, vis8mlp = mlp 만
            flt = (lambda mod, fqn: isinstance(mod, torch.nn.Linear) and "mlp" in fqn) if part == "vis8mlp" else None
            for blk in m.visual.blocks:
                quantize_(blk, int8_dynamic_activation_int8_weight(), **({"filter_fn": flt} if flt else {}))
            E.vis_compile = True
        elif part.startswith("lmskip"):
            n = int(part[6:])
            bi = block_influence(E, m.model.layers[:a.layer])
            cand = sorted((i for i in bi if 0 < i < a.layer - 1), key=lambda i: bi[i])[:n]
            for i in cand:
                m.model.layers[i] = _Skip(True)
            E.layers = list(m.model.layers[:a.layer])
            info["lm_skipped"] = sorted(cand); info["lm_bi"] = {i: round(bi[i], 4) for i in sorted(bi)}
        elif part.startswith("visskip"):
            n = int(part[7:])
            bi = block_influence(E, m.visual.blocks)
            cand = sorted((i for i in bi if 0 < i < len(m.visual.blocks) - 1), key=lambda i: bi[i])[:n]
            for i in cand:
                m.visual.blocks[i]._laq_skip = True              # context_engine._VisBatchGraph 가 건너뜀(배치 경로만 사용)
            info["vis_skipped"] = sorted(cand); info["vis_bi"] = {i: round(bi[i], 4) for i in sorted(bi)}
        else:
            raise ValueError(part)
    torch.set_float32_matmul_precision("highest")        # torchao.quantize_ 가 TF32 로 바꾸는 것 되돌림(teacher-lite 메모)
    if a.compile and variant not in ("base", "fp32") and any(p.startswith("lm") for p in variant.split("+")):
        for L in m.model.layers:
            if not isinstance(L, _Skip):
                L.forward = torch.compile(L.forward, dynamic=False)
    return info


def ms(f):
    torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); return r, 1000 * (time.perf_counter() - t)


@torch.no_grad()
def measure(E):
    out = []
    for k, (imgs, prev, prompt) in enumerate(FR):
        E.vcache.clear(); E.vision(prev, reuse=True)
        if k == 0:                                     # 그래프 캡처·예열(절반 장 배치)
            E.run(imgs, prompt, reuse=True); E.vcache.clear(); E.vision(prev, reuse=True)
        r = E.run(imgs, prompt, reuse=True)
        out.append(dict(H=r["H"].float().cpu(), ids=r["ids"].cpu(), vis_ms=r["vis_ms"], ctx_ms=r["ctx_ms"], total_ms=r["total_ms"]))
    return out


ref = None
summary = []
for v in a.variants.split(","):
    m = load(torch.float32 if v == "fp32" else torch.bfloat16)
    E = ContextEngine(m, proc, layer=a.layer, graph=False)
    info = apply(m, E, v)
    t0 = time.time()
    rows = measure(E)
    st = rows[1:] if len(rows) > 1 else rows
    sm = dict(variant=v, gpu=gpu, geom=a.geom, compile=a.compile, P=int(rows[0]["ids"].numel()),
              vis_ms=round(sum(r["vis_ms"] for r in st) / len(st), 1), ctx_ms=round(sum(r["ctx_ms"] for r in st) / len(st), 1),
              total_ms=round(sum(r["total_ms"] for r in st) / len(st), 1), peak_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2), **info)
    if ref is None:                                     # 첫 변형이 기준(fp32 를 맨 앞에 두면 fp32 기준)
        ref = rows
    if ref is not None:
        c_all, c_txt, c_img, c_min = [], [], [], []
        for r0, r1 in zip(ref[1:], rows[1:]):
            cs = F.cosine_similarity(r1["H"], r0["H"], dim=-1)
            isimg = r0["ids"] == E.IMG
            c_all.append(float(cs.mean())); c_txt.append(float(cs[~isimg].mean())); c_img.append(float(cs[isimg].mean())); c_min.append(float(cs.min()))
        sm.update(cos_all=round(sum(c_all) / len(c_all), 5), cos_txt=round(sum(c_txt) / len(c_txt), 5),
                  cos_img=round(sum(c_img) / len(c_img), 5), cos_min=round(min(c_min), 4))
    print("SUMMARY", json.dumps({k: v_ for k, v_ in sm.items() if not k.endswith("_bi")}, ensure_ascii=False), flush=True)
    summary.append(sm)
    del E, m
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
json.dump(dict(summary=summary), open(os.path.join(a.out, f"quant_bench{a.tag}.json"), "w"), indent=1, ensure_ascii=False)
