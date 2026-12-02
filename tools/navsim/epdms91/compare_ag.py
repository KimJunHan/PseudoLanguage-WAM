# 신규(2026-12-01): NAVSIM EPDMS ≥ 91 — compare_switch.py 사본. 수정: 정합 검사의 '기존 선택' = 기존 최종 폴더(--old)의 picks.npz new 열
#   (기존 최종 = 교체 판정기 적용 결과와 직접 비교). 기본 접미사 = 기존 최종 _safetyfilter_ec_switch 대 새 _safetyfilter_ec_agswitch. 아래는 원본 머리말.
# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — 교체 판정기 적용 결과 비교·정합 검사(ec_consistency/compare_csv.py 를 접미사 인자로 일반화한 사본). 선택·튜닝 없음.
"""navtest: 시드마다 full_s{s}<--old>(기존 최종) vs full_s{s}<--new>(새) 공식 CSV(average_all_frames 행과 token 별 점수).
  정합 검사: 자기 선택·직전 token 선택이 둘 다 기존과 같은 token 은 두 CSV 의 하위 점수·score 가 같아야 한다(다르면 오류).
  3 시드 평균 token 점수의 로그 단위(136) 짝지은 부트스트랩 10,000 회. navhard: navhard_epdms.txt 의 합산 EPDMS 를 옮겨 적는다.
사용: $NAVSIM_PY tools/navsim/ec_consistency/compare_csv.py --ev evaluation/grpo_navsim_safe_20261116 --seeds 0 1 2 --out <json>
"""
import argparse
import glob
import json
import os
import pickle
import re

import numpy as np
import pandas as pd

COLS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance", "ego_progress",
        "time_to_collision_within_bound", "lane_keeping", "history_comfort", "two_frame_extended_comfort", "score"]


def csv_of(d):
    fs = sorted(glob.glob(os.path.join(d, "epdms", "*.csv")))
    if len(fs) != 1:
        raise RuntimeError(f"{d}: CSV {len(fs)} 개")
    df = pd.read_csv(fs[0])
    avg = df[df["token"] == "average_all_frames"].iloc[0]
    return df[df["token"] != "average_all_frames"].set_index("token"), avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--infos", default="data/infos/navsim_20261019/navsim_navtest.pkl")
    ap.add_argument("--old", default="_safetyfilter_ec_switch")   # 수정(2026-12-01)
    ap.add_argument("--new", default="_safetyfilter_ec_agswitch")   # 수정(2026-12-01)
    ap.add_argument("--pick-old-key", default="ec", help="새 picks.npz 안에서 기존 선택 열 이름")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = {"navtest": {}, "navhard": {}}
    olds, news = [], []
    for s in a.seeds:
        o, oa = csv_of(os.path.join(a.ev, f"full_s{s}{a.old}"))
        n, na = csv_of(os.path.join(a.ev, f"full_s{s}{a.new}"))
        pk = np.load(os.path.join(a.ev, f"full_s{s}{a.new}", "picks.npz"))
        po = np.load(os.path.join(a.ev, f"full_s{s}{a.old}", "picks.npz"))   # 수정(2026-12-01): 기존 최종 선택
        assert np.array_equal(po["tokens"], pk["tokens"]) and np.array_equal(po["prev"], pk["prev"])
        same = pk["new"] == po["new"]
        sm = dict(zip(pk["tokens"].astype(str), same))
        keep = [t for t, p in zip(pk["tokens"].astype(str), pk["prev"].astype(str)) if sm[t] and (p == "" or sm[p])]
        oo, nn = o.loc[keep, COLS].to_numpy(float), n.loc[keep, COLS].to_numpy(float)
        if not np.array_equal(np.isnan(oo), np.isnan(nn)) or not np.allclose(np.nan_to_num(oo), np.nan_to_num(nn), atol=1e-9, rtol=0):   # 수정(2026-12-01): 같은 pred 인데 공식 채점기 ego_progress 가 부동소수 순서 차로 ≤ 2.8e-11 다름(실측, 27 token) — 허용 오차 1e-12 → 1e-9
            raise RuntimeError(f"s{s}: 선택이 같은 token {len(keep)} 의 점수가 기존 CSV 와 다르다")
        rep["navtest"][f"s{s}"] = dict(old={c: float(oa[c]) * 100 for c in COLS}, new={c: float(na[c]) * 100 for c in COLS},
                                       switch=float((~same).mean()), consistency_checked_tokens=len(keep))
        olds.append(o["score"]); news.append(n.loc[o.index, "score"])
        hn = os.path.join(a.ev, f"full_s{s}_navhard{a.new}", "epdms", "navhard_epdms.txt")
        ho = os.path.join(a.ev, f"full_s{s}_navhard{a.old}", "epdms", "navhard_epdms.txt")
        g = lambda f: float(re.search(r"\(combined\) = ([0-9.]+)", open(f).read()).group(1)) * 100 if os.path.exists(f) else None
        rep["navhard"][f"s{s}"] = dict(old=g(ho), new=g(hn))
        if os.path.exists(os.path.join(a.ev, f"full_s{s}_navhard{a.new}", "picks.npz")):   # 수정(2026-12-01): navhard 교체율
            ph = np.load(os.path.join(a.ev, f"full_s{s}_navhard{a.new}", "picks.npz")); qo = np.load(os.path.join(a.ev, f"full_s{s}_navhard{a.old}", "picks.npz"))
            assert np.array_equal(ph["tokens"], qo["tokens"])
            rep["navhard"][f"s{s}"]["diff_vs_old"] = float((ph["new"] != qo["new"]).mean())
    O = pd.concat(olds, axis=1).mean(1)
    N = pd.concat(news, axis=1).mean(1)
    infos = pickle.load(open(a.infos, "rb"))["infos"]
    lg = {x["navsim_token"]: x["log_name"] for x in infos if x.get("is_eval_frame")}
    g = np.unique([lg[t] for t in O.index], return_inverse=True)[1]
    d = (N - O).to_numpy()
    G = g.max() + 1
    sd, sn = np.bincount(g, d, G), np.bincount(g, None, G)
    r = np.random.default_rng(0)
    m = np.array([(w * sd).sum() / (w * sn).sum() for w in (np.bincount(r.integers(0, G, G), minlength=G) for _ in range(10000))])
    rep["navtest"]["seed_mean"] = dict(old=float(O.mean() * 100), new=float(N.mean() * 100), delta=float(d.mean() * 100),
                                       ci95=[float(np.percentile(m, 2.5) * 100), float(np.percentile(m, 97.5) * 100)], frac_le0=float((m <= 0).mean()))
    hv = [rep["navhard"][f"s{s}"] for s in a.seeds]   # 수정(2026-12-01): navhard 3 시드 평균
    if all(h["old"] is not None and h["new"] is not None for h in hv):
        rep["navhard"]["seed_mean"] = dict(old=float(np.mean([h["old"] for h in hv])), new=float(np.mean([h["new"] for h in hv])))
    json.dump(rep, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
