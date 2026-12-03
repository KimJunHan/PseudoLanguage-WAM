# 신규(2026-12-03): 통합 C2 최종 val 요약 — docs/c2_final_prereg_20261203.md §4 형식 그대로(값 비교만, 판정 규칙 바꾸지 않음).
import ast
import glob
import json
import re

import numpy as np

S3 = "hipad_nusc_c2final_stage3_sft_mcmc"
SEEDS = (0, 1, 2)
PAPER = {"mAP": .424, "NDS": .535, "mAP_normal": .571, "tracking/amota": .406, "L2_avg": .56, "col_avg": .0007}     # HiP-AD 논문 Table 3·4 (충돌 0.07 % = 비율 0.0007)
CUR = {"mAP": .4218, "NDS": .5310, "mAP_normal": .5521, "tracking/amota": .4013, "L2_avg": .4975, "col_avg": .000364}  # 현재 모델, 장면 초기화 규약(docs/nusc_scene_leak_check_20261203.md §4)


def last_metrics(out):
    logs = sorted(glob.glob(f"{out}/eval_*.log"))
    for l in reversed(open(logs[-1]).read().splitlines()):
        if l.startswith("{'mAP'"):
            return {k: (float(v) if isinstance(v, str) else v) for k, v in ast.literal_eval(re.sub(r"\b(nan|inf)\b", r"'\1'", l)).items()}
    raise SystemExit(f"지표 줄 없음 {logs[-1]}")


O = [f"results/eval_{S3}_s{s}_val" for s in SEEDS]
M = [last_metrics(o) for o in O]
Pp = [json.load(open(f"{o}/planning_nusc.json")) for o in O]
for m, p in zip(M, Pp):
    m["L2_avg"] = p["L2"]["avg"]; m["col_avg"] = p["obj_box_col"]["avg"]
lines = [f"{S3} 시드 {SEEDS} val 1 회(장면 경계 초기화, 결정적 커널, 사전 고정 rescore)"]
res = {}
for k in ("mAP", "NDS", "mAP_normal", "tracking/amota", "L2_avg", "col_avg"):
    v = np.array([m[k] for m in M]); better = (v.mean() < PAPER[k]) if k in ("L2_avg", "col_avg") else (v.mean() > PAPER[k])
    res[k] = dict(mean=float(v.mean()), std=float(v.std(ddof=1)), seeds=[float(x) for x in v], paper=PAPER[k], current=CUR[k], better_than_paper=bool(better))
    lines.append(f"{k:16s} 평균 {v.mean():.4f} ± {v.std(ddof=1):.4f} {[round(float(x), 4) for x in v]} | HiP-AD 논문 {PAPER[k]} ({'우수' if better else '미달'}) | 현재 모델 {CUR[k]}")
json.dump(res, open("results/c2_final_20261203/summary_final.json", "w"), indent=1)
open("results/c2_final_20261203/summary_final.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
