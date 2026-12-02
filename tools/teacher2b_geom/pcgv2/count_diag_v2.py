# 수정(2026-11-26, 설계 검토 D 반영): 새 파일. v2 시험판 보고 전용 진단(판정에 안 씀) — 개수 줄 정확도와 v1 대비 표.
"""개수 줄: 누락 비율, 선언 K = 실제 줄 수 비율, (K − 정답 수)·(줄 수 − K) 분포를 정답 수 구간별로.
v1 대비: 정답 수 구간별 상한 도달률, 보호 조건 값, 재현율(전체·깊이 구간별) — 두 eval.json 과 두 생성 파일에서."""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot")); sys.path.insert(0, str(ROOT / "tools/teacher2b_geom/pcgv2"))
import pcg_common as P1  # noqa: E402
import pcg_common_v2 as P2  # noqa: E402
BINS = [0, 1, 3, 6, 10, 15, 20, 30, 100]


def b(n):
    k = int(np.digitize(n, BINS)) - 1
    return f"{BINS[k]}-{BINS[k + 1] - 1}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2_gen", default="results/teacher2b_geom_20261126/pcgv2/q2b_v2/gen_eval.jsonl")
    ap.add_argument("--v2_eval", default="results/teacher2b_geom_20261126/pcgv2/q2b_v2/eval.json")
    ap.add_argument("--v1_gen", default="results/teacher_geom_pilot_20261125/q2b/gen_eval.jsonl")
    ap.add_argument("--v1_eval", default="results/teacher_geom_pilot_20261125/q2b/eval.json")
    ap.add_argument("--rows", default="results/teacher2b_geom_20261126/pcgv2/data/eval_trainsubB.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gt = {(r["token"], r["cam"]): r["n_obj"] for r in map(json.loads, open(ROOT / a.rows))}
    out = {}
    cnt = defaultdict(list); miss = 0; n = 0
    for g in map(json.loads, open(ROOT / a.v2_gen)):
        objs, bad, nd = P2.parse_answer(g["gen_text"], with_count=True)
        ng = gt[(g["token"], g["cam"])]; n += 1
        if nd is None:
            miss += 1
        cnt[b(ng)].append((nd, len(objs), ng, bool(g["hit_max"])))
    out["count_line_missing_frac"] = miss / n
    allc = [x for v in cnt.values() for x in v if x[0] is not None]
    out["declared_eq_lines_frac"] = float(np.mean([d == m for d, m, _, _ in allc]))
    out["declared_eq_gt_frac"] = float(np.mean([d == g for d, _, g, _ in allc]))
    out["by_ngt"] = {}
    for k in sorted(cnt, key=lambda s: int(s.split("-")[0])):
        v = [x for x in cnt[k] if x[0] is not None]
        out["by_ngt"][k] = dict(n=len(cnt[k]), hit_max=float(np.mean([x[3] for x in cnt[k]])),
                                K_minus_gt_mean=float(np.mean([d - g for d, _, g, _ in v])) if v else None,
                                K_minus_gt_abs_med=float(np.median([abs(d - g) for d, _, g, _ in v])) if v else None,
                                lines_minus_K_mean=float(np.mean([m - d for d, m, _, _ in v])) if v else None,
                                declared_eq_lines=float(np.mean([d == m for d, m, _, _ in v])) if v else None)
    h1 = defaultdict(list)
    for g in map(json.loads, open(ROOT / a.v1_gen)):
        h1[b(gt[(g["token"], g["cam"])])].append(bool(g["hit_max"]))
    out["hit_max_by_ngt_v1_v2"] = {k: [float(np.mean(h1[k])), out["by_ngt"][k]["hit_max"]] for k in out["by_ngt"]}
    e1 = json.load(open(ROOT / a.v1_eval)); e2 = json.load(open(ROOT / a.v2_eval))
    keys = sorted(k for k in e2 if k.startswith("teacher_recall"))
    out["v1_v2"] = dict(guards=[e1["guards"], e2["guards"]], **{k: [e1.get(k), e2.get(k)] for k in keys})
    # 해석 규칙(§7, 측정 전 고정): 재현율 ≥ v1 − .05 이고 물체 비 ≥ 0.7 이어야 '반복 해소'라고 말한다(덜 써서 사라진 것 배제)
    out["loop_fix_claim_ok"] = bool(e2["teacher_recall"] >= e1["teacher_recall"] - 0.05 and e2["guards"]["obj_ratio"] >= 0.7)
    json.dump(out, open(ROOT / a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
