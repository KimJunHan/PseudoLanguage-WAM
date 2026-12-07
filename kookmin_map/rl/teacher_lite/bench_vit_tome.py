# 시각 인코더 안 ToMe(학습 없음, context_engine._tome_step) 시간·충실도. 기준 = ToMe 없는 배치 시각 + 18 층 문맥.
#   잡음 바닥: 원래 영상별 시각 경로(HF 와 같은 커널) 문맥 vs 배치 시각 문맥 — 둘 다 bf16, 같은 수식(커널만 다름).
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=<gpu> .venvs/teacher/bin/python rl/teacher_lite/bench_vit_tome.py --geom v4h:6
import argparse, json, os, sys, time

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
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--configs", default="24:32;16:24;16:48;8:24;8:40")   # start:r (층 start 부터 층마다 r 개 지움)
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.set_float32_matmul_precision("highest")
model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval()
del model.model.layers[18:]
model.to("cuda")
geom, nimg = a.geom.split(":"); nimg = int(nimg)
proc = S.make_processor(a.model, 200 * 28 * 28 if geom == "v2" else 448 * 896)
E = ContextEngine(model, proc, graph=False)
sys0 = S.system_text({}, "qwen_default")
meta = json.load(open(os.path.join(a.frames, "meta.json")))


def ms(f, rep=3):
    out = f(); torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(rep): out = f()
    torch.cuda.synchronize(); return out, 1000 * (time.perf_counter() - t) / rep


def load(k):
    d = os.path.join(a.frames, f"{k:03d}")
    prev = [Image.open(os.path.join(d, f"prev_{c}.jpg")).convert("RGB") for c in CAMS]
    cur = [Image.open(os.path.join(d, f"cur_{c}.jpg")).convert("RGB") for c in CAMS]
    if geom == "v4h":
        prev, cur = [im.resize((896, 448)) for im in prev], [im.resize((896, 448)) for im in cur]
    h = nimg // 2
    text = B.join_prompt(B.build_prompt_parts(4, (0.0, 40.0), (meta[k]["speed"], 0.0, 0.0)))
    return prev[:h] + cur[:h], proc.apply_chat_template(S.build_messages(sys0, text, nimg), tokenize=False, add_generation_prompt=True)


def ctx(feats, grids, prompt):
    ids = E.input_ids(prompt, grids)
    emb, pos = E.embed_inputs(ids, feats, grids)
    return E.context(emb, pos).float(), ids[0] == E.IMG


cfgs = [None] + [dict(start=int(c.split(":")[0]), r=int(c.split(":")[1])) for c in a.configs.split(";")]
rows = {str(c): [] for c in cfgs}; rows["noise_orig"] = []
data = [load(k) for k in range(min(a.n, len(meta)))]
with torch.no_grad():
    ref = []
    for k, (imgs, prompt) in enumerate(data):                 # 잡음 바닥: 원래 영상별 경로
        E.vis_batch = False; E.vis_graph = False; E.vcache.clear()   # 기준 경로는 그래프 없이(eager)
        fo, go = E.vision(imgs, reuse=False); fo, go = fo.clone(), go.clone()   # 그래프 출력 메모리 참조 끊기(아래에서 그래프 해제)
        E.vgraphs.clear(); E.vcache.clear(); torch.cuda.empty_cache()
        ref.append(ctx(fo, go, prompt))
    E.vis_batch = True; E.vis_graph = True
    base = []
    for c in cfgs:
        E.vis_tome = c; E.vbgraphs.clear(); torch.cuda.empty_cache()
        for k, (imgs, prompt) in enumerate(data):
            (f, g), t = ms(lambda: (E.vcache.clear(), E.vision(imgs, reuse=False))[1])
            H, isimg = ctx(f, g, prompt)
            if c is None:
                base.append(H)
                cs = F.cosine_similarity(ref[k][0], H, dim=-1)
                rows["noise_orig"].append(dict(cos_txt=float(cs[~isimg].mean()), cos_txt_min=float(cs[~isimg].min()), cos_img=float(cs[isimg].mean()), cos_last=float(cs[-1])))
            cs = F.cosine_similarity(H, base[k], dim=-1)
            rows[str(c)].append(dict(vis_ms=t, cos_txt=float(cs[~isimg].mean()), cos_txt_min=float(cs[~isimg].min()), cos_img=float(cs[isimg].mean()), cos_last=float(cs[-1])))
        r = rows[str(c)]
        print(c, {kk: round(sum(x[kk] for x in r) / len(r), 4) for kk in r[0]}, "min txt", round(min(x["cos_txt_min"] for x in r), 4), flush=True)
r = rows["noise_orig"]
print("noise_orig(영상별 vs 배치)", {kk: round(sum(x[kk] for x in r) / len(r), 4) for kk in r[0]}, "min txt", round(min(x["cos_txt_min"] for x in r), 4))
json.dump(dict(geom=a.geom, gpu=torch.cuda.get_device_name(0), rows=rows), open(os.path.join(a.out, f"vit_tome{a.tag}.json"), "w"), indent=1)
