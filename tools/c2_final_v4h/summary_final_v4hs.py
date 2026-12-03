# 신규(2026-12-04): summary_final_v4hgm.py 사본 — 추가 등록 C(교사 v4HS) 판 경로(v4hs)만 바꿈.
# 신규(2026-12-03 23시대): summary_final_v4hs.py 사본 — 추가 등록 B(학습형 지도 사전) 판 경로(v4hs)만 바꿈. 원 머리말: summary_final_v4h.py 사본 — 추가 등록 A1(v4H reghead 교사 기하) 판 경로(v4hs)만 바꿈. 값 비교 보고, 판정 규칙 없음.
#   바뀐 점: 단일 실행(시드 0), 기존 순차 규약(test_seq.py), 현재 모델 값 = 순차 규약 값, 출력 results/c2_final_v4h_20261203/. 판정 규칙 없음(값 비교 보고).
import ast
import glob
import json
import re

S3 = "hipad_nusc_c2final_v4hs_stage3_sft_mcmc"
OUT = "results/eval_hipad_nusc_c2final_v4hs_stage3_sft_mcmc_s0_val"
R = "results/c2_final_v4hs_20261203"
PAPER = {"mAP": .424, "NDS": .535, "mAP_normal": .571, "tracking/amota": .406, "L2_avg": .56, "col_avg": .0007}     # HiP-AD 논문 Table 3·4 (충돌 0.07 % = 비율 0.0007)
CUR = {"mAP": .4247, "NDS": .5326, "mAP_normal": .5521, "tracking/amota": .4013, "L2_avg": .4923, "col_avg": .000396}  # 현재 모델, 기존 순차 규약


def last_metrics(out):
    logs = sorted(glob.glob(f"{out}/eval_*.log"))
    for l in reversed(open(logs[-1]).read().splitlines()):
        if l.startswith("{'mAP'"):
            return {k: (float(v) if isinstance(v, str) else v) for k, v in ast.literal_eval(re.sub(r"\b(nan|inf)\b", r"'\1'", l)).items()}
    raise SystemExit(f"지표 줄 없음 {logs[-1]}")


m = last_metrics(OUT)
p = json.load(open(f"{OUT}/planning_nusc.json"))
m["L2_avg"] = p["L2"]["avg"]; m["col_avg"] = p["obj_box_col"]["avg"]
lines = [f"{S3} 시드 0 val 1 회(기존 순차 규약, 결정적 커널, 사전 고정 rescore)"]
res = {}
for k in ("mAP", "NDS", "mAP_normal", "tracking/amota", "L2_avg", "col_avg"):
    v = float(m[k]); low = k in ("L2_avg", "col_avg")
    bp = v < PAPER[k] if low else v > PAPER[k]; bc = v < CUR[k] if low else v > CUR[k]
    res[k] = dict(value=v, paper=PAPER[k], current=CUR[k], better_than_paper=bool(bp), better_than_current=bool(bc))
    lines.append(f"{k:16s} {v:.4f} | HiP-AD 논문 {PAPER[k]} ({'우수' if bp else '미달'}) | 현재 모델(순차) {CUR[k]} ({'우수' if bc else '미달'})")
json.dump(res, open(f"{R}/summary_final.json", "w"), indent=1)
open(f"{R}/summary_final.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
