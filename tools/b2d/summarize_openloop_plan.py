# 수정(2026-11-12): B2D 결정적 최종 평가 준비 — 새 파일. tools/test.py --out results.pkl 의 표본별 metric_results 를
#   models/loader/bench2drive/dataset.py evaluate 의 계획 블록과 같은 식(fut_valid_flag 표본 평균)으로 요약해 JSON 으로 남긴다.
#   (evaluate 는 화면에만 찍는다.) 두 results.pkl 을 주면(--compare) 표본별 plan_temp_2hz·지표가 비트 동일인지도 확인한다(결정성 검사).
#   사용: python tools/b2d/summarize_openloop_plan.py <results.pkl> --out <plan_b2d.json> [--compare <다른 results.pkl>]
import argparse
import json
import pickle
import sys

import numpy as np

KEYS = ["plan_L2_1s", "plan_L2_2s", "plan_L2_3s", "plan_obj_col_1s", "plan_obj_col_2s", "plan_obj_col_3s",
        "plan_obj_box_col_1s", "plan_obj_box_col_2s", "plan_obj_box_col_3s"]


def load(p):
    import functools
    import torch
    tl = torch.load
    torch.load = functools.partial(tl, map_location="cpu", weights_only=False)
    try:
        with open(p, "rb") as f:
            return pickle.load(f)   # 저장소 자체 평가 산출물(tools/test.py --out) — 외부 입력 아님
    finally:
        torch.load = tl


def summarize(res):
    v = [r["metric_results"] for r in res if r["metric_results"]["fut_valid_flag"]]
    if not v:
        raise SystemExit("유효 표본 0")
    out = {k: float(np.mean([m[k] for m in v])) for k in KEYS}
    out["plan_L2_avg"] = float(np.mean([out[f"plan_L2_{s}s"] for s in (1, 2, 3)]))
    out["plan_obj_box_col_avg_pct"] = float(100 * np.mean([out[f"plan_obj_box_col_{s}s"] for s in (1, 2, 3)]))
    out["n_valid"], out["n_total"] = len(v), len(res)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default=None)
    a = ap.parse_args()
    res = load(a.results)
    s = summarize(res)
    if a.compare:
        ref = load(a.compare)
        if len(ref) != len(res):
            raise SystemExit(f"표본 수 다름 {len(res)} vs {len(ref)}")
        n_plan = sum(not np.array_equal(np.asarray(r.get("img_bbox", r)["plan_temp_2hz"]), np.asarray(q.get("img_bbox", q)["plan_temp_2hz"]))
                     for r, q in zip(res, ref))
        n_met = sum(any(r["metric_results"][k] != q["metric_results"][k] for k in KEYS) for r, q in zip(res, ref))
        s["compare"] = {"other": a.compare, "n_plan_not_bitwise_equal": int(n_plan), "n_metric_differs": int(n_met)}
    json.dump(s, open(a.out, "w"), indent=1)
    print(json.dumps(s, indent=1))
    if a.compare and (s["compare"]["n_plan_not_bitwise_equal"] or s["compare"]["n_metric_differs"]):
        sys.exit(2)


if __name__ == "__main__":
    main()
