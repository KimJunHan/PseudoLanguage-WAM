# 교사 문맥 경로 학습 없는 토큰 축소(token_reduce.py) 시간·충실도 — 기준 = 축소 없는 18 층 문맥(bench_context 의 ctx, HF 와 cos 1.0 확인됨).
#   충실도: 원래 길이로 되돌린 은닉의 토큰별 cos (전체 / 텍스트 토큰 / 영상 토큰 / 마지막 토큰). 학생(최종 v4HS2)은 18 층 문맥 전체를 입력으로 받는다.
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=<gpu> .venvs/teacher/bin/python rl/teacher_lite/bench_reduce.py --geom v4h:6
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
import token_reduce as TR  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--out", default="/workspace/sv/rl/teacher_lite/results_ctx")
ap.add_argument("--geom", default="v4h:6")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--layer", type=int, default=18)
ap.add_argument("--configs", default="t0.95;t0.9;m0.25;m0.5;m0.75;m0.5,b0.3;t0.9,m0.5;t0.9,m0.5,b0.3;t0.9,m0.75,b0.3")
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.set_float32_matmul_precision("highest")
model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval()
del model.model.layers[a.layer:]
model.to("cuda")
geom, nimg = a.geom.split(":"); nimg = int(nimg)
proc = S.make_processor(a.model, 200 * 28 * 28 if geom == "v2" else 448 * 896)
E = ContextEngine(model, proc, layer=a.layer, graph=False)
sys0 = S.system_text({}, "qwen_default")
meta = json.load(open(os.path.join(a.frames, "meta.json")))


def parse(c):
    kw = {}
    for p in c.split(","):
        if p.startswith("t"): kw["tau"] = float(p[1:])
        if p.startswith("m"): kw["ratio"] = float(p[1:])
        if p.startswith("b"): kw["beta"] = float(p[1:])
    return kw


def ms(f):
    torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); return r, 1000 * (time.perf_counter() - t)


cfgs = a.configs.split(";")
res = {c: [] for c in ["full"] + cfgs}
for k in range(min(a.n, len(meta))):
    d = os.path.join(a.frames, f"{k:03d}")
    prev = [Image.open(os.path.join(d, f"prev_{c}.jpg")).convert("RGB") for c in CAMS]
    cur = [Image.open(os.path.join(d, f"cur_{c}.jpg")).convert("RGB") for c in CAMS]
    if geom == "v4h":
        prev, cur = [im.resize((896, 448)) for im in prev], [im.resize((896, 448)) for im in cur]
    h = nimg // 2
    imgs = prev[:h] + cur[:h]
    text = B.join_prompt(B.build_prompt_parts(4, (0.0, 40.0), (meta[k]["speed"], 0.0, 0.0)))
    prompt = proc.apply_chat_template(S.build_messages(sys0, text, nimg), tokenize=False, add_generation_prompt=True)
    with torch.no_grad():
        feats, grids = E.vision(imgs, reuse=False)
        E.vbgraphs.clear(); E.vcache.clear(); torch.cuda.empty_cache()   # 시각 그래프 메모리 반납(GPU0 은 CARLA 와 공유)
        ids = E.input_ids(prompt, grids)
        emb, pos = E.embed_inputs(ids, feats, grids)
        if k == 0: E.context(emb, pos)                                    # 데우기
        Href, t_full = ms(lambda: E.context(emb, pos))
        Href = Href.float()
        isimg = ids[0] == E.IMG
        res["full"].append(dict(ms=t_full, K=ids.shape[1]))
        for c in cfgs:
            kw = parse(c)
            if k == 0: TR.reduced_context(E, ids, emb, pos, grids, n_prev=h, **kw)
            (H, st), t = ms(lambda: TR.reduced_context(E, ids, emb, pos, grids, n_prev=h, **kw))
            (_, _, _, _), t_plan = ms(lambda: TR.plan(ids, emb, grids, E.IMG, n_prev=h, **kw))
            cs = F.cosine_similarity(H.float(), Href, dim=-1)
            res[c].append(dict(ms=t, plan_ms=t_plan, K=st["K"], img_kept=st["img_kept"] / st["img"], cos_all=float(cs.mean()), cos_all_min=float(cs.min()),
                               cos_txt=float(cs[~isimg].mean()), cos_txt_min=float(cs[~isimg].min()), cos_img=float(cs[isimg].mean()), cos_last=float(cs[-1])))
    print(k, {c: (round(v[-1]["ms"], 1), v[-1]["K"], round(v[-1].get("cos_txt", 1), 4)) for c, v in res.items()}, flush=True)

summ = []
for c, rows in res.items():
    st = rows[1:] if len(rows) > 1 else rows
    m = {kk: round(sum(r[kk] for r in st) / len(st), 4) for kk in st[0]}
    if c != "full":
        m["cos_txt_min"] = round(min(r["cos_txt_min"] for r in rows), 4); m["cos_all_min"] = round(min(r["cos_all_min"] for r in rows), 4)
    m["cfg"] = c; summ.append(m); print("SUMMARY", json.dumps(m), flush=True)
json.dump(dict(geom=a.geom, gpu=torch.cuda.get_device_name(0), summary=summ), open(os.path.join(a.out, f"reduce_bench{a.tag}.json"), "w"), indent=1)
