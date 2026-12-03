# 수정(2026-12-03): 새 파일 — ablation 실험 2 표: (i) 존재(클래스별 GT 주석 대비), (ii) 거리 vs LiDAR·시선 속도 vs 레이더(GT 짝 물체).
"""입력 = exist_geom.py 가 같은 폴더에 만든 자체 산출물(eg_pred/eg_gt/eg_pair[_exp1].pkl). 출력 eg_summary[_exp1].json, eg_tables[_exp1].md.
  python tools/ablation_teacher_2fold/analyze_eg.py [--exp1]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/ablation_teacher_2fold_20261203"
DET = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
BINS = [("0-20", 0, 20), ("20-30", 20, 30), ("30-50", 30, 50)]
RNG = np.random.default_rng(20261203)


def ratio_ci(num, den, scenes, n=1000):
    num = np.asarray(num, float); den = np.asarray(den, float)
    if den.sum() == 0:
        return None
    us, inv = np.unique(np.asarray(scenes), return_inverse=True)
    sn = np.bincount(inv, num, len(us)); sd = np.bincount(inv, den, len(us))
    idx = RNG.integers(0, len(us), size=(n, len(us)))
    bs = sn[idx].sum(1) / np.maximum(sd[idx].sum(1), 1e-9)
    return [float(num.sum() / den.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def prf(pred, gt, g=2):
    tp = pred[f"tp{g}"].astype(float)
    cov = gt[f"cov{g}"].astype(float)
    P = ratio_ci(tp, np.ones(len(pred)), pred.scene) if len(pred) else None
    R = ratio_ci(cov, np.ones(len(gt)), gt.scene) if len(gt) else None
    F = (2 * P[0] * R[0] / (P[0] + R[0])) if (P and R and P[0] + R[0] > 0) else None
    return dict(P=P, R=R, F1=F, n_pred=int(len(pred)), n_gt=int(len(gt)))


def err_stats(e, scenes, tols):
    e = np.asarray(e, float); ok = np.isfinite(e); e = e[ok]; sc = np.asarray(scenes)[ok]
    if len(e) == 0:
        return dict(n=0)
    ae = np.abs(e)
    out = dict(n=int(len(e)), bias=float(e.mean()), mae=ratio_ci(ae, np.ones(len(ae)), sc), median=float(np.median(ae)),
               p90=float(np.percentile(ae, 90)))
    for t in tols:
        out[f"le{t}"] = float((ae <= t).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp1", action="store_true")
    a = ap.parse_args()
    sfx = "_exp1" if a.exp1 else ""
    Pd = pd.read_pickle(OUT / f"eg_pred{sfx}.pkl"); Gd = pd.read_pickle(OUT / f"eg_gt{sfx}.pkl"); Pa = pd.read_pickle(OUT / f"eg_pair{sfx}.pkl")
    for d in (Pd, Pa):
        d.loc[d.src == "gt_tok", "teacher"] = "GT"
    # 행 정의: (이름, 분할, 조건)
    if a.exp1:
        ROWS = [("in-fold", "train", lambda d: d.src == "regen_infold"), ("OOF(재생성)", "train", lambda d: d.src == "regen_oof"),
                ("OOF(캐시)", "train", lambda d: d.src == "teacher"), ("정답 토큰", "train", lambda d: d.src == "gt_tok")]
        tok_ok = set(Pd[Pd.src == "regen_infold"].token) & set(Pd[Pd.src == "regen_oof"].token)
        Pd, Gd, Pa = (d[d.token.isin(tok_ok)] for d in (Pd, Gd, Pa))
    else:
        ROWS = [("교사 A", "val", lambda d: (d.src == "teacher") & (d.teacher == "A")),
                ("교사 B", "val", lambda d: (d.src == "teacher") & (d.teacher == "B")),
                ("정답 토큰", "val", lambda d: d.src == "gt_tok"),
                ("교사 A", "train", lambda d: (d.src == "teacher") & (d.teacher == "A")),
                ("교사 B", "train", lambda d: (d.src == "teacher") & (d.teacher == "B")),
                ("정답 토큰", "train", lambda d: d.src == "gt_tok")]
    # GT 행: 교사 A 행의 GT = 교사 A 가 답한 프레임의 GT
    tokT = {k: set(Pd[(Pd.src == "teacher") & (Pd.teacher == k)].token) for k in "AB"}

    def gt_of(name, split, cond):
        g = Gd[Gd.split == split]
        if name == "교사 A":
            return g[(g.src == "teacher") & g.token.isin(tokT["A"])]
        if name == "교사 B":
            return g[(g.src == "teacher") & g.token.isin(tokT["B"])]
        src = {"정답 토큰": "gt_tok", "in-fold": "regen_infold", "OOF(재생성)": "regen_oof", "OOF(캐시)": "teacher"}[name]
        return g[g.src == src]

    S = dict(existence={}, distance={}, radial_velocity={}, confusion={})
    L = []
    f3 = lambda x: "–" if x is None else f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]"  # noqa: E731
    f2 = lambda x: "–" if x is None else f"{x:.3f}"  # noqa: E731
    # ---------------- (i) 존재
    L.append("## (i) 존재 — 교사 보고 물체 vs nuScenes GT 주석(10 클래스, LiDAR+레이더 점 ≥ 1, ≤ 50 m), 클래스 일치 탐욕 짝(중심 거리)\n")
    L.append("| 분할 | 행 | 보고 수 | GT 수 | P@1m | P@2m | P@4m | R@2m (GT 전체) | R@2m (정답 8 칸 선택 GT) | F1@2m |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for name, split, cond in ROWS:
        p = Pd[(Pd.split == split) & cond(Pd)]; g = gt_of(name, split, cond)
        r = {f"g{gg}": prf(p, g, gg) for gg in (1, 2, 4)}
        r8 = prf(p, g[g.label8], 2)
        S["existence"][f"{split}|{name}"] = dict(overall=r, recall_label8=r8["R"])
        L.append(f"| {split} | {name} | {len(p)} | {len(g)} | {f3(r['g1']['P'])} | {f3(r['g2']['P'])} | {f3(r['g4']['P'])} | {f3(r['g2']['R'])} | "
                 f"{f3(r8['R'])} | {f2(r['g2']['F1'])} |")
    for split in ("val",) if not a.exp1 else ("train",):
        L.append(f"\n### {split} — 클래스별 @2 m (P / R(GT 전체) / F1, 괄호 = 보고 수 / GT 수)\n")
        names = [n for n, s, _ in ROWS if s == split]
        L.append("| 클래스 | " + " | ".join(names) + " |"); L.append("|---|" + "---|" * len(names))
        for c in DET:
            cells = []
            for name, s, cond in ROWS:
                if s != split:
                    continue
                p = Pd[(Pd.split == split) & cond(Pd) & (Pd.name == c)]; g = gt_of(name, split, cond); g = g[g.name == c]
                r = prf(p, g, 2); S["existence"].setdefault(f"{split}|{name}|class", {})[c] = r
                cells.append(f"{r['P'][0] if r['P'] else float('nan'):.3f} / {r['R'][0] if r['R'] else float('nan'):.3f} / "
                             f"{r['F1'] if r['F1'] is not None else float('nan'):.3f} ({r['n_pred']}/{r['n_gt']})")
            L.append(f"| {c} | " + " | ".join(cells) + " |")
        L.append(f"\n### {split} — 거리 구간·정지/이동별 @2 m (P 는 보고 거리·보고 운동, R 은 GT 거리·GT 운동 기준)\n")
        L.append("| 조건 | " + " | ".join(names) + " |"); L.append("|---|" + "---|" * len(names))
        conds = [(f"{b} m", lambda p, lo=lo, hi=hi: (p.r_rep >= lo) & (p.r_rep < hi), lambda g, lo=lo, hi=hi: (g.r_gt >= lo) & (g.r_gt < hi))
                 for b, lo, hi in BINS]
        conds += [("정지", lambda p: p.motion == "static", lambda g: ~g.moving), ("이동", lambda p: p.motion == "moving", lambda g: g.moving)]
        for cname, pc, gc in conds:
            cells = []
            for name, s, cond in ROWS:
                if s != split:
                    continue
                p = Pd[(Pd.split == split) & cond(Pd)]; p = p[pc(p)]; g = gt_of(name, split, cond); g = g[gc(g)]
                r = prf(p, g, 2); S["existence"].setdefault(f"{split}|{name}|cond", {})[cname] = r
                cells.append(f"P {r['P'][0] if r['P'] else float('nan'):.3f} · R {r['R'][0] if r['R'] else float('nan'):.3f} · "
                             f"F1 {r['F1'] if r['F1'] is not None else float('nan'):.3f} ({r['n_pred']}/{r['n_gt']})")
            L.append(f"| {cname} | " + " | ".join(cells) + " |")
    # 클래스 혼동(클래스 무관 2 m 짝)
    sp = "train" if a.exp1 else "val"
    tsrc = "regen_infold" if a.exp1 else "teacher"
    p = Pd[(Pd.split == sp) & (Pd.src == tsrc) & Pd.ag_gt_name.notna()]
    cm = pd.crosstab(p.name, p.ag_gt_name).reindex(index=DET, columns=DET, fill_value=0)
    S["confusion"] = cm.to_dict()
    L.append(f"\n### {sp} — 클래스 혼동({'in-fold' if a.exp1 else '교사 A+B'}, 클래스 무관 2 m 짝; 행 = 보고 클래스, 열 = GT 클래스, 값 = 행 비율)\n")
    L.append("| 보고 \\ GT | " + " | ".join(c[:6] for c in DET) + " | n |"); L.append("|---|" + "---|" * (len(DET) + 1))
    for c in DET:
        row = cm.loc[c]; n = int(row.sum())
        L.append(f"| {c} | " + " | ".join(f"{(v / n if n else 0):.2f}" for v in row.values) + f" | {n} |")
    # ---------------- (ii) 거리 vs LiDAR
    L.append("\n## (ii-a) 거리 — 클래스 일치 2 m 짝 물체, e = r_보고 − r_LiDAR (r_LiDAR = 짝 GT 3D 상자 안 비지면 LiDAR 점 BEV 거리 중앙값, 점 ≥ 3)\n")
    L.append("기준 행 'GT 상자 중심' = r_GT − r_LiDAR(주석 중심과 보이는 표면의 차이 = 측정 방식 바닥).\n")
    L.append("| 분할 | 행 | 조건 | n | 편향 m | MAE m [95 %] | 중앙 \\|e\\| | P90 \\|e\\| | ≤0.5 m | ≤1 m | ≤2 m |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")

    def dist_rows(name, split, d, e_fun):
        subs = [("전체", d)] + [(f"{b} m", d[(d.r_gt >= lo) & (d.r_gt < hi)]) for b, lo, hi in BINS] + \
               [("정지", d[~d.moving]), ("이동", d[d.moving])]
        for cn, dd in subs:
            st = err_stats(e_fun(dd), dd.scene, (0.5, 1, 2)); S["distance"][f"{split}|{name}|{cn}"] = st
            if st["n"]:
                L.append(f"| {split} | {name} | {cn} | {st['n']} | {st['bias']:+.2f} | {f3(st['mae'])} | {st['median']:.2f} | {st['p90']:.2f} | "
                         f"{st['le0.5']:.2f} | {st['le1']:.2f} | {st['le2']:.2f} |")
    for name, split, cond in ROWS:
        d = Pa[(Pa.split == split) & cond(Pa) & (Pa.n_l >= 3)]
        dist_rows(name, split, d, lambda x: x.r_rep - x.r_L_med)
    for split in sorted(set(s for _, s, _ in ROWS)):
        d = Pa[(Pa.split == split) & (Pa.src == "gt_tok") & (Pa.n_l >= 3)]
        dist_rows("GT 상자 중심", split, d, lambda x: x.r_gt - x.r_L_med)
    # 클래스별(주 분할)
    L.append(f"\n### {sp} — 거리 MAE(m) 클래스별 (n)\n")
    names = [n for n, s, _ in ROWS if s == sp]
    L.append("| 클래스 | " + " | ".join(names) + " |"); L.append("|---|" + "---|" * len(names))
    for c in DET:
        cells = []
        for name, s, cond in ROWS:
            if s != sp:
                continue
            d = Pa[(Pa.split == sp) & cond(Pa) & (Pa.n_l >= 3) & (Pa.name == c)]
            st = err_stats(d.r_rep - d.r_L_med, d.scene, (1,)); S["distance"][f"{sp}|{name}|class|{c}"] = st
            cells.append(f"{st['mae'][0]:.2f} ({st['n']})" if st["n"] else "–")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    # ---------------- (ii) 시선 속도 vs 레이더
    L.append("\n## (ii-b) 속도 — 같은 짝 물체, e = v_r,보고 − v_r,레이더 (보고 속도 벡터 = 속력 × 운동 방위, 정지 = 0; 레이더 = 짝 GT 상자 + 0.5 m 안 점의 자차 운동 보정 시선 속도 중앙값, 점 ≥ 1)\n")
    L.append("기준 행: '속도 0' = 같은 물체에 0 을 보고했을 때, 'GT 주석 속도' = nuScenes 주석 속도 벡터의 같은 시선 성분(측정 바닥). 보고 운동이 <na> 인 칸 제외.\n")
    L.append("| 분할 | 행 | 조건 | n | 편향 m/s | MAE m/s [95 %] | 중앙 \\|e\\| | P90 \\|e\\| | ≤0.5 | ≤1 | ≤2 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")

    def vr_rows(name, split, d, e_fun):
        subs = [("전체", d)] + [(f"{b} m", d[(d.r_gt >= lo) & (d.r_gt < hi)]) for b, lo, hi in BINS] + \
               [("정지", d[~d.moving]), ("이동", d[d.moving])]
        for cn, dd in subs:
            st = err_stats(e_fun(dd), dd.scene, (0.5, 1, 2)); S["radial_velocity"][f"{split}|{name}|{cn}"] = st
            if st["n"]:
                L.append(f"| {split} | {name} | {cn} | {st['n']} | {st['bias']:+.2f} | {f3(st['mae'])} | {st['median']:.2f} | {st['p90']:.2f} | "
                         f"{st['le0.5']:.2f} | {st['le1']:.2f} | {st['le2']:.2f} |")
    for name, split, cond in ROWS:
        d = Pa[(Pa.split == split) & cond(Pa) & (Pa.n_r >= 1) & np.isfinite(Pa.vr_rep)]
        vr_rows(name, split, d, lambda x: x.vr_rep - x.vr_radar)
        if name != "정답 토큰":
            vr_rows(f"속도 0 ({name} 짝)", split, d, lambda x: 0.0 - x.vr_radar)
    for split in sorted(set(s for _, s, _ in ROWS)):
        d = Pa[(Pa.split == split) & (Pa.src == "gt_tok") & (Pa.n_r >= 1)]
        vr_rows("GT 주석 속도", split, d, lambda x: x.vr_gtann - x.vr_radar)
    L.append(f"\n### {sp} — 시선 속도 MAE(m/s) 클래스별 (n)\n")
    L.append("| 클래스 | " + " | ".join(names) + " |"); L.append("|---|" + "---|" * len(names))
    for c in DET:
        cells = []
        for name, s, cond in ROWS:
            if s != sp:
                continue
            d = Pa[(Pa.split == sp) & cond(Pa) & (Pa.n_r >= 1) & np.isfinite(Pa.vr_rep) & (Pa.name == c)]
            st = err_stats(d.vr_rep - d.vr_radar, d.scene, (1,)); S["radial_velocity"][f"{sp}|{name}|class|{c}"] = st
            cells.append(f"{st['mae'][0]:.2f} ({st['n']})" if st["n"] else "–")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    json.dump(S, open(OUT / f"eg_summary{sfx}.json", "w"), indent=1, default=float)
    open(OUT / f"eg_tables{sfx}.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
