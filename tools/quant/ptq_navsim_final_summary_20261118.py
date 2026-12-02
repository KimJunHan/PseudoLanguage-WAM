# 수정(2026-11-18): NAVSIM 최종 모델 PTQ 표 요약 — 새 파일(CPU 전용, 읽기만).
"""scripts/navsim/run_ptq_navsim_final_20261118.sh 산출을 모아 EPDMS 표(navtest·navhard two-stage, 필터 없음/있음)를 만든다. PDMS 는 보고하지 않는다.
원 정밀도 기준 = 체인 결과 evaluation/grpo_navsim_safe_20261116/full_s{s}[_navhard][_safetyfilter]/epdms.
잡음 바닥(분할·필터 여부마다) = 시드·반복(nondet_a, nondet_b) 의 |EPDMS(비결정) − EPDMS(원 정밀도 결정적)| 중 최댓값.
QAD(양자화 인식 증류) 후보 판정 = 시드 평균 저하(원 − 행) > 바닥 (navtest 필터 없음·있음 각각). 보조: 로그 단위 짝 부트스트랩 95% 구간(navtest).
사용: python tools/quant/ptq_navsim_final_summary_20261118.py --root results/navsim_ptq_final_20261118 --seeds 0 1
"""
import argparse
import glob
import json
import os
import pickle
import re

import numpy as np
import pandas as pd

EV = "evaluation/grpo_navsim_safe_20261116"
NAVTEST_INFOS = "data/infos/navsim_20261019/navsim_navtest.pkl"
ROWS = ["nondet_a", "nondet_b", "int8_bb", "int8_bbdec", "fp8_bb"]   # 수정(2026-11-18, 조정자 결정 1): 비결정 2 회 #이전 ["nondet", ...]
NONDET = ("nondet_a", "nondet_b")
SUB = ["no_at_fault_collisions", "drivable_area_compliance", "time_to_collision_within_bound", "ego_progress", "lane_keeping"]


def navtest_csv(d):
    fs = sorted(glob.glob(f"{d}/*.csv"))
    if not fs:
        return None
    df = pd.read_csv(fs[-1], index_col=0)
    avg = df[df.token == "average_all_frames"]
    tok = df[df.token != "average_all_frames"].set_index("token")
    if not tok.valid.astype(str).eq("True").all():
        raise SystemExit(f"{fs[-1]}: valid 아닌 token")
    return dict(epdms=float(avg.iloc[0]["score"]) if len(avg) else float(tok.score.astype(float).mean()),
                sub={k: float(avg.iloc[0][k]) if len(avg) else float(tok[k].astype(float).mean()) for k in SUB},
                per_token=tok.score.astype(float), csv=fs[-1])


def navhard_txt(d):
    p = f"{d}/navhard_epdms.txt"
    if not os.path.exists(p):
        return None
    m = re.search(r"EPDMS navhard two-stage \(combined\) = ([\d.]+)\s+\(stage one ([\d.]+), stage two ([\d.]+)\)", open(p).read())
    return dict(epdms=float(m.group(1)), stage1=float(m.group(2)), stage2=float(m.group(3)), txt=p) if m else None


def log_boot(d_tok, logmap, n=10000, seed=0):
    logs = np.array([logmap[t] for t in d_tok.index])
    u, inv = np.unique(logs, return_inverse=True)
    s = np.bincount(inv, weights=d_tok.values); c = np.bincount(inv)
    rng = np.random.default_rng(seed)
    bs = np.empty(n)
    for i in range(n):
        k = rng.integers(0, len(u), len(u))
        bs[i] = s[k].sum() / c[k].sum()
    return float(d_tok.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--allow-partial", action="store_true", help="수정(2026-11-18): 스모크 전용 — 행 token 집합이 기준(전체 navtest)과 달라도 진행")
    a = ap.parse_args()
    infos = pickle.load(open(NAVTEST_INFOS, "rb"))["infos"]
    logmap = {x["navsim_token"]: x["log_name"] for x in infos if x.get("is_eval_frame")}
    res = {}
    for s in a.seeds:
        r = res[s] = {}
        for filt in ("", "_safetyfilter"):
            r[("navtest", "fp", filt)] = navtest_csv(f"{EV}/full_s{s}{filt}/epdms")
            r[("navhard", "fp", filt)] = navhard_txt(f"{EV}/full_s{s}_navhard{filt}/epdms")
            for row in ROWS:
                r[("navtest", row, filt)] = navtest_csv(f"{a.root}/s{s}/navtest_{row}{filt}/epdms")
                r[("navhard", row, filt)] = navhard_txt(f"{a.root}/s{s}/navhard_{row}{filt}/epdms")
    lines = ["# NAVSIM 최종 모델 PTQ 표 (EPDMS ×100; navhard = two-stage combined)", ""]
    out = dict(seeds=a.seeds, rows={}, floor={}, qad={})
    for sp in ("navtest", "navhard"):
        for filt in ("", "_safetyfilter"):
            tag = f"{sp}{' + 안전 필터' if filt else ''}"
            lines += [f"## {tag}", "", "| 행 | " + " | ".join(f"시드 {s}" for s in a.seeds) + " | 시드 평균 | 원 대비 Δ(평균) |"
                      + (" 로그 부트스트랩 Δ 95% 구간(시드 평균) |" if sp == "navtest" else ""),
                      "|---" * (len(a.seeds) + 3 + (sp == "navtest")) + "|"]
            fpv = [res[s][(sp, "fp", filt)] for s in a.seeds]
            fpm = np.mean([v["epdms"] for v in fpv]) if all(fpv) else None
            # 잡음 바닥
            # 수정(2026-11-18, 조정자 결정 1): 바닥 = 시드·반복(nondet_a, nondet_b) 전체의 |비결정 − 결정적 기준| 최댓값
            pairs = [(res[s][(sp, r_, filt)], f_) for s, f_ in zip(a.seeds, fpv) for r_ in NONDET]
            floor = max(abs(n_["epdms"] - f_["epdms"]) for n_, f_ in pairs) if all(n_ and f_ for n_, f_ in pairs) else None
            out["floor"][tag] = floor
            for row in ["fp"] + ROWS:
                vs = [res[s][(sp, row, filt)] for s in a.seeds]
                if not all(vs):
                    lines.append(f"| {row} | " + " | ".join("—" if v is None else f"{100 * v['epdms']:.2f}" for v in vs) + " | — | — |" + (" — |" if sp == "navtest" else ""))
                    continue
                if sp == "navtest" and not a.allow_partial and all(fpv):   # 수정(2026-11-18): 재스모크 — 부분 행을 전체 기준과 섞어 비교하지 않게
                    for v, f_ in zip(vs, fpv):
                        if set(v["per_token"].index) != set(f_["per_token"].index):
                            raise SystemExit(f"{tag} {row}: token 집합이 원 기준과 다르다({len(v['per_token'])} vs {len(f_['per_token'])})")
                m = float(np.mean([v["epdms"] for v in vs]))
                dl = m - fpm if fpm is not None else None
                ci = ""
                if sp == "navtest" and row != "fp" and all(fpv):
                    d = sum((v["per_token"] - f_["per_token"].loc[v["per_token"].index]) for v, f_ in zip(vs, fpv)) / len(vs)
                    mu, lo, hi = log_boot(d, logmap)
                    ci = f" [{100 * lo:+.2f}, {100 * hi:+.2f}] |"
                    out["rows"].setdefault(tag, {})[row + "_ci"] = (lo, hi)
                elif sp == "navtest":
                    ci = " — |"
                lines.append(f"| {row} | " + " | ".join(f"{100 * v['epdms']:.2f}" for v in vs) + f" | {100 * m:.2f} | "
                             + ("—" if dl is None or row == "fp" else f"{100 * dl:+.2f}") + " |" + ci)
                out["rows"].setdefault(tag, {})[row] = dict(per_seed=[v["epdms"] for v in vs], mean=m, delta=dl)
                if row != "fp" and row not in NONDET and dl is not None and floor is not None:
                    out["qad"].setdefault(tag, {})[row] = dict(drop=-dl, floor=floor, exceeds=bool(-dl > floor))
            lines += ["", f"잡음 바닥(시드 × 비결정 2 회의 |비결정 − 원| 최댓값) = {'—' if floor is None else f'{100 * floor:.2f}'}", ""]
    lines += ["## QAD 후보 판정(저하 > 잡음 바닥) — 실행하지 않음, 보고만", ""]
    for tag, d in out["qad"].items():
        for row, v in d.items():
            lines.append(f"- {tag} {row}: 저하 {100 * v['drop']:+.2f} vs 바닥 {100 * v['floor']:.2f} → {'QAD 후보' if v['exceeds'] else '불필요'}")
    md = "\n".join(lines)
    open(f"{a.root}/summary.md", "w").write(md + "\n")
    json.dump(out, open(f"{a.root}/summary.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(md)


if __name__ == "__main__":
    main()
