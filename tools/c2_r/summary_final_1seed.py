# 신규(2026-12-05): 통합 C2 최종(현 교사) 단일 시드 판 val 요약 — tools/c2_r/summary_final.py(해시 고정, 무수정)의 사본.
#   추가 등록 docs/c2_final_1seed_addendum_20261205.md 를 따른다. 바뀐 점: 시드 0 한 번(시드 평균·표준편차 없음),
#   주 보고 = 기존 순차 규약(test_seq.py), 부록 = 장면 초기화 규약(test.py, 등록 원 규약), 현재 모델 값은 규약별 값.
#   출력 results/c2_final_1seed_20261203/summary_final.{txt,json}. 판정 규칙 없음(값 비교 보고, 우수/미달 그대로).
import ast
import glob
import json
import os
import re

S3 = "hipad_nusc_c2final_stage3_sft_mcmc"
R = "results/c2_final_1seed_20261203"
RUNS = {
    "sequential(headline)": (f"results/eval_{S3}_s0_val",
                             {"mAP": .4247, "NDS": .5326, "mAP_normal": .5521, "tracking/amota": .4013, "L2_avg": .4923, "col_avg": .000396}),
    "scenereset(appendix)": (f"results/eval_{S3}_s0_val_scenereset",
                             {"mAP": .4218, "NDS": .5310, "mAP_normal": .5521, "tracking/amota": .4013, "L2_avg": .4975, "col_avg": .000364}),
}
PAPER = {"mAP": .424, "NDS": .535, "mAP_normal": .571, "tracking/amota": .406, "L2_avg": .56, "col_avg": .0007}     # HiP-AD 논문 Table 3·4 (충돌 0.07 % = 비율 0.0007)


def last_metrics(out):
    logs = sorted(glob.glob(f"{out}/eval_*.log"))
    for l in reversed(open(logs[-1]).read().splitlines()):
        if l.startswith("{'mAP'"):
            return {k: (float(v) if isinstance(v, str) else v) for k, v in ast.literal_eval(re.sub(r"\b(nan|inf)\b", r"'\1'", l)).items()}
    raise SystemExit(f"지표 줄 없음 {logs[-1]}")


lines, res = [], {}
for name, (out, cur) in RUNS.items():
    if not os.path.exists(f"{out}/planning_nusc.json"):
        if name.startswith("sequential"):
            raise SystemExit(f"주 보고 결과 없음 {out}")
        lines.append(f"[{name}] 결과 없음 {out}"); continue
    m = last_metrics(out)
    p = json.load(open(f"{out}/planning_nusc.json"))
    m["L2_avg"] = p["L2"]["avg"]; m["col_avg"] = p["obj_box_col"]["avg"]
    lines.append(f"[{name}] {S3} 시드 0 val 1 회(결정적 커널, 사전 고정 rescore) — {out}")
    res[name] = {}
    for k in ("mAP", "NDS", "mAP_normal", "tracking/amota", "L2_avg", "col_avg"):
        v = float(m[k]); low = k in ("L2_avg", "col_avg")
        bp = v < PAPER[k] if low else v > PAPER[k]; bc = v < cur[k] if low else v > cur[k]
        res[name][k] = dict(value=v, paper=PAPER[k], current=cur[k], better_than_paper=bool(bp), better_than_current=bool(bc))
        lines.append(f"  {k:16s} {v:.4f} | HiP-AD 논문 {PAPER[k]} ({'우수' if bp else '미달'}) | 현재 모델(같은 규약) {cur[k]} ({'우수' if bc else '미달'})")
json.dump(res, open(f"{R}/summary_final.json", "w"), indent=1)
open(f"{R}/summary_final.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
