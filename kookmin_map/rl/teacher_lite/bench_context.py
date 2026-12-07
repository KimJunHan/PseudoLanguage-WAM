# 최종 모델(v4H 계열) 교사 문맥 경로 시간·충실도 측정 — 가중치는 지금 v2 fold A 병합 교사(같은 Qwen2-VL-2B 구조)로 대신한다.
#   시간은 구조·토큰 수로 정해지므로 v4H 가중치가 와도 같은 입력 기하면 같다(머리 reghead 만 추가).
#   기하: v2 = 지금 입력(12 장, max_pixels 200·28²), v4h = 448×896 영상(장당 512 토큰) × N 장(2 = 전방 2 프레임, 6, 12 = 6 캠 × 2 프레임).
#   경로: hf = 시각(재사용 없음) + HF 언어 모델 28 층 전체, ctx = 엔진(LAYER 층까지, 그래프 없음), ctx_g = + 길이 구간 CUDA 그래프,
#         reuse = ctx_g + 직전 프레임 시각 특징 재사용(장의 절반만 새로 인코딩, 0.5 s 주기 폐루프 상황).
#   충실도: HF hidden_states[LAYER] 대비 토큰별 cos 평균·최소, 최대 절대 차.
#   (sv 컨테이너) CUDA_VISIBLE_DEVICES=<gpu> .venvs/teacher/bin/python rl/teacher_lite/bench_context.py --geoms v2,v4h:2,v4h:6,v4h:12
import argparse
import json
import os
import sys
import time

VLA = "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"
sys.path.insert(0, VLA)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_teacher_shim as SH  # noqa: E402

B = SH.install(2040)
import sft_common as S  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Qwen2VLForConditionalGeneration  # noqa: E402

from context_engine import ContextEngine  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--out", default="/workspace/sv/rl/teacher_lite/results_ctx")
ap.add_argument("--geoms", default="v2,v4h:2,v4h:6,v4h:12")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--layer", type=int, default=18)
ap.add_argument("--no_lm_graph", action="store_true", help="언어 모델 길이 구간 그래프 생략(메모리 절약, 효과도 작음)")
ap.add_argument("--tag", default="")
a = ap.parse_args()
torch.set_float32_matmul_precision("highest")
os.makedirs(a.out, exist_ok=True)
model = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval()
del model.model.layers[a.layer:]                                   # LAYER 층 이후는 문맥 경로에서 안 씀 → 메모리 절약(hf 시간도 LAYER 층까지)
model.to("cuda")
sys0 = S.system_text({}, "qwen_default")
meta = json.load(open(os.path.join(a.frames, "meta.json")))
gpu = torch.cuda.get_device_name(0)


def frames(k, geom, nimg):
    d = os.path.join(a.frames, f"{k:03d}")
    prev = [Image.open(os.path.join(d, f"prev_{c}.jpg")).convert("RGB") for c in CAMS]
    cur = [Image.open(os.path.join(d, f"cur_{c}.jpg")).convert("RGB") for c in CAMS]
    if geom == "v4h":
        prev, cur = [im.resize((896, 448)) for im in prev], [im.resize((896, 448)) for im in cur]
    h = nimg // 2
    return prev[:h] + cur[:h], prev[:h]


def ms(f):
    torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); return r, 1000 * (time.perf_counter() - t)


summary = []
for gs in a.geoms.split(","):
    geom, nimg = (gs.split(":") + ["12"])[:2]
    nimg = int(nimg)
    proc = S.make_processor(a.model, 200 * 28 * 28 if geom == "v2" else 448 * 896)
    E = ContextEngine(model, proc, layer=a.layer)
    rows = []
    for k in range(min(a.n, len(meta))):
        imgs, prev = frames(k, geom, nimg)
        text = B.join_prompt(B.build_prompt_parts(4, (0.0, 40.0), (meta[k]["speed"], 0.0, 0.0)))
        prompt = proc.apply_chat_template(S.build_messages(sys0, text, nimg), tokenize=False, add_generation_prompt=True)
        with torch.no_grad():
            # hf: 시각 재사용 없이 + 언어 모델 전체(28 층) 순전파
            E.vcache.clear(); E.use_graph = False; E.vis_batch = False
            (feats, grids), t_vis = ms(lambda: E.vision(imgs, reuse=False))   # 영상별 시각(기존 엔진 경로)
            E.vcache.clear(); E.vis_batch = True
            if k == 0: E.vision(imgs, reuse=False); E.vcache.clear()          # 배치 그래프 캡처(시간 제외)
            (feats_b, _), t_visb = ms(lambda: E.vision(imgs, reuse=False))
            ids = E.input_ids(prompt, grids)
            emb, pos = E.embed_inputs(ids, feats, grids)
            # 기준 은닉·hf 시간: HF 언어 모델 경로 그대로(자체 마스크·회전 위치, 층은 LAYER 까지만 남김) 마지막 층 출력(norm 전)
            cap = {}
            hk = E.lm.layers[a.layer - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
            _, t_hf = ms(lambda: E.lm(inputs_embeds=emb, position_ids=pos, use_cache=False, return_dict=True))
            hk.remove(); Href = cap.pop("h")[0].float()
            # ctx: LAYER 층까지만(그래프 없음)
            H1, t_ctx = ms(lambda: E.context(emb, pos))
            # ctx_g: 길이 구간 그래프
            E.use_graph = not a.no_lm_graph
            E.context(emb, pos)                                   # 첫 호출 = 캡처(시간 제외)
            H2, t_ctxg = ms(lambda: E.context(emb, pos).clone())
            # reuse: 직전 프레임 장이 캐시에 있는 상태에서 전체 호출(시각 + 토큰화 + 문맥)
            E.vcache.clear(); E.vision(prev, reuse=True)
            if k == 0: E.run(imgs, prompt, reuse=True); E.vcache.clear(); E.vision(prev, reuse=True)   # 절반 장 배치 그래프 캡처
            r = E.run(imgs, prompt, reuse=True)
        cs1 = torch.nn.functional.cosine_similarity(H1.float(), Href, dim=-1)
        cs2 = torch.nn.functional.cosine_similarity(H2.float(), Href, dim=-1)
        row = dict(k=k, P=int(ids.shape[1]), hf_ms=round(t_vis + t_hf, 1), vis_ms=round(t_vis, 1), visb_ms=round(t_visb, 1), hf_lm_ms=round(t_hf, 1),
                   ctx_ms=round(t_ctx, 1), ctxg_ms=round(t_ctxg, 1), reuse_vis_ms=round(r["vis_ms"], 1), reuse_total_ms=round(r["total_ms"], 1),
                   cos_ctx=float(cs1.mean()), cos_ctxg=float(cs2.mean()), cos_ctxg_min=float(cs2.min()),
                   maxdiff_ctxg=float((H2.float() - Href).abs().max()), same_ctx_ctxg=bool(torch.equal(H1, H2)))
        rows.append(row); print(gs, json.dumps(row), flush=True)
    st = rows[1:] if len(rows) > 1 else rows
    avg = lambda k: round(sum(r[k] for r in st) / len(st), 1)
    sm = dict(geom=gs, gpu=gpu, P=rows[0]["P"], **{k: avg(k) for k in ("hf_ms", "vis_ms", "visb_ms", "hf_lm_ms", "ctx_ms", "ctxg_ms", "reuse_vis_ms", "reuse_total_ms")},
              cos_ctxg=round(min(r["cos_ctxg"] for r in rows), 5), cos_ctxg_min=round(min(r["cos_ctxg_min"] for r in rows), 5),
              peak_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print("SUMMARY", json.dumps(sm), flush=True)
    summary.append(sm)
    for g in E.graphs.values(): del g
    E.graphs.clear(); E.vgraphs.clear(); E.vcache.clear(); torch.cuda.empty_cache()
json.dump(dict(summary=summary), open(os.path.join(a.out, f"context_bench{a.tag}.json"), "w"), indent=1, ensure_ascii=False)
