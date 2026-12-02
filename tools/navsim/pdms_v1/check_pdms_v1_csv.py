"""수정(2026-11-16): navsim v1.1 PDMS 점수 CSV 무결성 검사 + 집계 (기존 navsim_check_pdm_csv.py 는 v2 EPDMS 용이라 그대로 둔다).

근거(navsim_v1_1 @3e8291b, navsim/planning/script/run_pdm_score.py):
  - 지표 캐시가 없는 장면은 경고만 하고 평가에서 뺀다(:126-131).
  - 에이전트/채점이 실패한 장면은 valid=False 로 남고(:97-100), 평균은 skipna 로 계산된다(:149).
그래서 devkit 평균은 "평가된 장면만의" 평균일 수 있다. 일부를 뺀 평균은 보고하지 않는다(no-skip):
기대 token 전부가 CSV 에 정확히 한 번 있고 valid 이며 score 가 유한해야 PDMS 를 출력한다.
기대 token = 채점에 쓴 scene_filter yaml 의 tokens. --infos 를 주면 우리 info pkl 의 eval_tokens 와도 같아야 한다.
"""
import argparse
import json
import pickle
import sys

import numpy as np
import pandas as pd
import yaml

SUB = ["no_at_fault_collisions", "drivable_area_compliance", "ego_progress",
       "time_to_collision_within_bound", "comfort", "driving_direction_compliance", "score"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--scene-filter", required=True, help="채점에 쓴 v1.1 scene_filter yaml")
    ap.add_argument("--infos", default=None, help="(선택) build_navsim_infos.py --kind test 산출 pkl — token 집합 일치 확인")
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    expected = set(yaml.safe_load(open(a.scene_filter))["tokens"])
    if not expected:
        raise SystemExit("기대 token 목록이 비었다")
    if a.infos:
        # 우리 파이프라인이 만든 info pkl(신뢰 가능한 내부 산출물)
        ev = set(pickle.load(open(a.infos, "rb"))["metadata"]["eval_tokens"] or [])
        if ev != expected:
            raise SystemExit(f"FAIL: info eval_tokens({len(ev)}) 와 scene_filter tokens({len(expected)}) 가 다르다")
    df = pd.read_csv(a.csv, index_col=0)
    rows = df[df["token"] != "average"]
    dup = rows["token"][rows["token"].duplicated()].tolist()
    extra = set(rows["token"]) - expected
    missing = expected - set(rows["token"])
    valid = rows["valid"].astype(str).str.lower().eq("true")
    bad = rows[~valid]
    nonfinite = rows[valid & ~np.isfinite(pd.to_numeric(rows["score"], errors="coerce"))]
    if dup or extra or missing or len(bad) or len(nonfinite):
        print(f"FAIL: missing {len(missing)}, invalid {len(bad)}, non-finite {len(nonfinite)}, dup {len(dup)}, "
              f"extra {len(extra)} / expected {len(expected)} — 점수를 보고하지 않는다", file=sys.stderr)
        print("missing 예:", sorted(missing)[:10], "invalid 예:", bad["token"].head(10).tolist(), file=sys.stderr)
        sys.exit(1)
    mean = rows[SUB].apply(pd.to_numeric, errors="coerce").mean()
    print(f"OK: {len(rows)} scenes, all valid (navsim v1.1 PDMS)")
    print(f"PDMS (score) = {mean['score']:.4f}")
    print(mean.to_string())
    if a.json_out:
        json.dump({"csv": a.csv, "num_scenes": int(len(rows)), "metric": "PDMS (navsim v1.1)",
                   **{k: float(v) for k, v in mean.items()}}, open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
