# 수정(2026-11-25): 사용자 지시 "교사 기하 개선 사전 시험 — 두 갈래(2B·7B) 원인 분리" — 새 파일(검토 반영 S6).
"""eval_pcg.py 결과 두 개(A, B — 같은 평가 집합 E)의 규칙 1·1b Δ 차(B − A)를 같은 장면 붓스트랩(1,000 회, seed 0, 짝지은 재표집)으로 비교.
해석 규칙(사전 등록): 95 % 구간이 0 을 포함하지 않을 때만 '차이 있음'. 형식 효과 = 새 형식 2B vs 현 교사, 크기 효과 = 7B vs 새 형식 2B.
사용: python compare_arms.py --a <eval_A.json> --b <eval_B.json> --out <json>"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A = json.load(open(a.a)); B = json.load(open(a.b))
    if A["scenes"] != B["scenes"]:
        raise RuntimeError("두 결과의 장면 목록이 다르다(같은 E 가 아님)")
    S = len(A["scenes"]); idx = np.random.default_rng(0).integers(0, S, (1000, S))
    out = dict(a=a.a, b=a.b)
    for rule in ("rule1", "rule1b", "rule1_secondary_s03"):
        pa, pb = A[rule]["per_scene"], B[rule]["per_scene"]
        if pa["m"] != pb["m"]:
            raise RuntimeError(f"{rule}: 놓침 집합이 다르다")
        m = np.array(pa["m"]); da = np.array(pa["t"]) - np.array(pa["c"]); db = np.array(pb["t"]) - np.array(pb["c"])
        bd = (db[idx].sum(1) - da[idx].sum(1)) / m[idx].sum(1)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        out[rule] = dict(delta_a=float(da.sum() / m.sum()), delta_b=float(db.sum() / m.sum()),
                         diff_b_minus_a=float((db.sum() - da.sum()) / m.sum()), ci95=[float(lo), float(hi)],
                         differs=bool(lo > 0 or hi < 0))
    for k in ("teacher_recall",):
        out[k] = dict(a=A[k], b=B[k])
    out["precision_at2m"] = dict(a=A["guards"]["precision_at2m"], b=B["guards"]["precision_at2m"])
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
