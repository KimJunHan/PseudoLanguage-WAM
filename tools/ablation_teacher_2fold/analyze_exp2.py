# 수정(2026-12-03): 새 파일 — ablation 교사 2-fold 실험 2 표(docs/ablation_teacher_2fold_20261203.md §3, CPU 전용).
"""exp2_objects.pkl / exp2_missed.pkl(같은 폴더에서 build_exp2.py 가 만든 자체 산출물) → exp2_summary.json + exp2_tables.md."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/teacher_geometry_sensors"))
import tg_common as T  # noqa: E402

OUT = ROOT / "results/ablation_teacher_2fold_20261203"
BINS = [("0-20", 0, 20), ("20-30", 20, 30), ("30-50", 30, 50), ("all<=50", 0, 50)]


def ci(v, sc):
    m, lo, hi, n = T.bootstrap_ci(np.asarray(v, float), np.asarray(sc), seed=20261203)
    return [m, lo, hi, n]


def rows_of(O, split, who):
    """who: 'A','B','GT@A','GT@B','teacher','GT'. GT@A = 교사 A 가 답한 프레임의 정답 토큰."""
    d = O[O.split == split] if split != "both" else O
    ta = set(d[(d.src == "teacher") & (d.teacher == "A")].token)
    if who in ("A", "B"):
        return d[(d.src == "teacher") & (d.teacher == who)]
    if who == "teacher":
        return d[d.src == "teacher"]
    if who == "GT":
        return d[d.src == "gt"]
    g = d[d.src == "gt"]
    return g[g.token.isin(ta)] if who == "GT@A" else g[~g.token.isin(ta)]


def obj_metrics(d):
    out = dict(n=int(len(d)))
    if not len(d):
        return out
    sup = (d.n_pad >= 3).astype(float)
    out["lidar_support"] = ci(sup, d.scene)
    out["no_lidar_support"] = ci(1 - sup, d.scene)
    s = d[d.n_pad >= 3]
    out["abs_r_minus_rLcen"] = ci((s.r_rep - s.r_L_cen).abs(), s.scene)
    out["r_minus_rLmin_signed"] = ci(s.r_rep - s.r_L_min, s.scene)
    out["median_abs_r_minus_rLcen"] = float((s.r_rep - s.r_L_cen).abs().median()) if len(s) else None
    out["gt_within_2m"] = ci((d.gt_d <= 2.0).astype(float), d.scene)
    rad = d[d.n_radar >= 1]
    out["radar_cov"] = float(len(rad) / len(d))
    out["abs_vr_err"] = ci((rad.vr_rep - rad.vr_radar).abs(), rad.scene)
    out["abs_vr_radar"] = ci(rad.vr_radar.abs(), rad.scene)   # 기준: 보고 속도 0 으로 둘 때의 오차
    return out


def main():
    O = pd.read_pickle(OUT / "exp2_objects.pkl")
    M = pd.read_pickle(OUT / "exp2_missed.pkl")
    summ = dict(n_objects=int(len(O)), n_missed_rows=int(len(M)), tables={})
    WHO = ["A", "GT@A", "B", "GT@B", "teacher", "GT"]
    for split in ("val", "train", "both"):
        S = {}
        for who in WHO:
            d0 = rows_of(O, split, who)
            W = {}
            for bn, lo, hi in BINS:
                d1 = d0[(d0.r_rep >= lo) & (d0.r_rep < hi)]
                W[bn] = {"all": obj_metrics(d1),
                         "rep_static": obj_metrics(d1[d1.motion == "static"]),
                         "rep_moving": obj_metrics(d1[d1.motion == "moving"]),
                         "gt_static": obj_metrics(d1[(d1.gt_d <= 2) & ~d1.gt_moving]),
                         "gt_moving": obj_metrics(d1[(d1.gt_d <= 2) & d1.gt_moving])}
            W["n_beyond50"] = int((d0.r_rep >= 50).sum())
            # 놓침
            m = M if split == "both" else M[M.split == split]
            if who in ("A", "B"):
                m = m[(m.src == "teacher") & (m.teacher == who)]
            elif who == "teacher":
                m = m[m.src == "teacher"]
            elif who == "GT":
                m = m[m.src == "gt"]
            else:
                ta = set(O[(O.src == "teacher") & (O.teacher == "A")].token)
                g = m[m.src == "gt"]
                m = g[g.token.isin(ta)] if who == "GT@A" else g[~g.token.isin(ta)]
            W["missed"] = {bn: ci((~m[(m.r_gt >= lo) & (m.r_gt < hi)].covered).astype(float), m[(m.r_gt >= lo) & (m.r_gt < hi)].scene)
                           for bn, lo, hi in BINS}
            W["missed_moving"] = {bn: ci((~m[(m.r_gt >= lo) & (m.r_gt < hi) & m.gt_moving].covered).astype(float),
                                         m[(m.r_gt >= lo) & (m.r_gt < hi) & m.gt_moving].scene) for bn, lo, hi in BINS}
            S[who] = W
        summ["tables"][split] = S
    json.dump(summ, open(OUT / "exp2_summary.json", "w"), indent=1, default=float)
    # 마크다운 표
    f = lambda x, p=2: "–" if (x is None or (isinstance(x, list) and (x[3] == 0 or not np.isfinite(x[0])))) else (  # noqa: E731
        f"{x[0]:.{p}f} [{x[1]:.{p}f}, {x[2]:.{p}f}]" if isinstance(x, list) else f"{x:.{p}f}")
    L = []
    for split in ("val", "train"):
        S = summ["tables"][split]
        L.append(f"\n### {split} — 보고 물체 vs LiDAR (비지면 점, 여유 0.5 m 상자)\n")
        L.append("| 행 | 거리 | n | LiDAR 지지율 | 지지 없음 | \\|r−r_L,cen\\| m | r−r_L,min m | GT 2 m 안 | 놓침(GT ≥5점) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for who in WHO:
            for bn, _, _ in BINS:
                x = S[who][bn]["all"]
                if not x.get("n"):
                    continue
                L.append(f"| {who} | {bn} | {x['n']} | {f(x['lidar_support'], 3)} | {f(x['no_lidar_support'], 3)} | "
                         f"{f(x['abs_r_minus_rLcen'])} | {f(x['r_minus_rLmin_signed'])} | {f(x['gt_within_2m'], 3)} | {f(S[who]['missed'][bn], 3)} |")
        L.append(f"\n### {split} — 레이더 시선 속도 |v_r(보고) − v_r(레이더)| m/s (보고 운동별; 괄호 = 레이더 점 있는 비율)\n")
        L.append("| 행 | 거리 | 전체 | 보고 정지 | 보고 이동 | GT 정지(2 m 짝) | GT 이동(2 m 짝) | 기준 \\|v_r(레이더)\\| (전체) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for who in WHO:
            for bn, _, _ in BINS:
                W = S[who][bn]
                if not W["all"].get("n"):
                    continue
                cell = lambda k: (f"{f(W[k].get('abs_vr_err'))} ({W[k].get('radar_cov', 0):.2f}, n={W[k]['n']})" if W[k].get("n") else "–")  # noqa: E731
                L.append(f"| {who} | {bn} | {cell('all')} | {cell('rep_static')} | {cell('rep_moving')} | {cell('gt_static')} | "
                         f"{cell('gt_moving')} | {f(W['all'].get('abs_vr_radar'))} |")
    open(OUT / "exp2_tables.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
