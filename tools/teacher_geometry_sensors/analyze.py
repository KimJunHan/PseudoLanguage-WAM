# 수정(2026-12-01): 사용자 지시 "교사 Qwen 인지 depth·속도·동적 객체 vs LiDAR·레이더·모델" — 새 파일(CPU 전용).
# 수정(2026-12-01 사용자 결정): 본문 모델 = 이전 언어 최종(lang) — 표 머리에 본문/대기 표시, 거리 표에 lang 열 추가(수치 계산 불변).
"""build_table.py 의 표 → 지표(§2 M1–M8) JSON + 마크다운 표.
  python tools/teacher_geometry_sensors/analyze.py
출력: results/teacher_geometry_sensors_20261201/{metrics.json, tables.md}
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tg_common as T  # noqa: E402

MODELS = list(T.MODELS)
CONDS = ["day", "rain", "night"]
COND_KO = {"day": "맑은 낮", "rain": "비(낮)", "night": "밤"}


def ci(v, sc):
    m, lo, hi, n = T.bootstrap_ci(v, sc)
    return dict(mean=m, lo=lo, hi=hi, n=n)


def fmt(d, p=2):
    if d is None or d["n"] == 0 or not np.isfinite(d["mean"]):
        return "–"
    return f"{d['mean']:.{p}f} [{d['lo']:.{p}f}, {d['hi']:.{p}f}]"


def teacher_vel(df, tag="t"):
    sp = df[f"{tag}_speed"].to_numpy(float)
    mv = (df[f"{tag}_motion"] == "moving").to_numpy()
    vx = np.zeros(len(df)); vy = np.zeros(len(df))
    for n, (m, s, sec) in enumerate(zip(mv, sp, df[f"{tag}_vsec"])):
        if m:
            u = T.sec_unit(sec); vx[n], vy[n] = s * u[0], s * u[1]
    na = (df[f"{tag}_motion"] == "na").to_numpy()
    vx[na] = np.nan; vy[na] = np.nan
    return vx, vy


def label_vel(df):
    vx = df.vx.to_numpy(float); vy = df.vy.to_numpy(float)
    sp = np.hypot(vx, vy)
    qx = np.zeros(len(df)); qy = np.zeros(len(df)); qs = np.round(sp, 1)
    for n in range(len(df)):
        if np.isfinite(sp[n]) and sp[n] >= T.MOVE_TH:
            u = T.sec_unit(T.sector_of(vx[n], vy[n])); qx[n], qy[n] = qs[n] * u[0], qs[n] * u[1]
    bad = ~np.isfinite(sp)
    qx[bad] = qy[bad] = qs[bad] = np.nan
    return qx, qy, qs


def model_mean(df, m, key):
    """시드 3 개 값의 물체별 평균(세 시드 모두 짝이 있는 물체만 유한)."""
    arr = np.stack([df[f"{m}_s{k}_{key}"].to_numpy(float) for k in T.SEEDS], 0)
    return arr


def per_seed_stat(df, m, fn):
    return [fn(df, f"{m}_s{k}") for k in T.SEEDS]


def main():
    gt = pd.read_pickle(os.path.join(T.OUT_DIR, "gt_table.pkl"))
    tt = pd.read_pickle(os.path.join(T.OUT_DIR, "teacher_table.pkl"))
    st = pd.read_pickle(os.path.join(T.OUT_DIR, "sample_table.pkl"))
    M = {}
    md = []
    for r in T.RUNS:
        if f"{r}_ok" not in gt:
            gt[f"{r}_ok"] = False
        for c in ("x", "y", "vx", "vy", "score"):
            if f"{r}_{c}" not in gt:
                gt[f"{r}_{c}"] = np.nan
    gt["r_gt"] = np.hypot(gt.x, gt.y)
    gt["spd_gt"] = np.hypot(gt.vx, gt.vy)
    gt["vel_ok"] = np.isfinite(gt.spd_gt)
    gt["mov_gt"] = gt.spd_gt >= T.MOVE_TH
    gt["bin"] = pd.cut(gt.r_gt, [b[0] for b in T.DIST_BINS] + [T.DIST_BINS[-1][1]], right=False,
                       labels=[f"{a}–{b}" if b < 99 else f"{a}+" for a, b in T.DIST_BINS])
    for m in MODELS:
        gt[f"{m}_all"] = np.all([gt[f"{m}_s{k}_ok"] for k in T.SEEDS], 0)
    gt["all_models"] = np.all([gt[f"{m}_all"] for m in MODELS], 0)

    # ------------------------------------------------ M1 짝·적용 범위
    n_t = len(tt)
    rc = tt.reason.value_counts().to_dict()
    lab = gt[gt.in_label8]
    M["match"] = dict(
        n_samples=int(len(st)), n_teacher_slots=int(n_t), slots_per_sample=float(n_t / len(st)),
        matched2=int(tt.matched2.sum()), matched4=int(tt.matched4.sum()),
        precision2=float(tt.matched2.mean()), precision4=float(tt.matched4.mean()),
        unmatched_reasons=rc,
        n_label_slots=int(st.n_label.sum()), label_in_cand=int(len(lab)),
        recall_label8_2m=float((lab.t_idx >= 0).mean()), recall_label8_4m=float((lab.t4_idx >= 0).mean()),
        n_cand_gt=int(len(gt)), recall_all_2m=float((gt.t_idx >= 0).mean()),
        vel_nan_cand=int((~gt.vel_ok).sum()),
        by_class={c: dict(n=int((tt.name == c).sum()), precision2=float(tt[tt.name == c].matched2.mean()) if (tt.name == c).any() else None)
                  for c in T.DET},
        by_cond={c: dict(n=int((tt.cond == c).sum()), precision2=float(tt[tt.cond == c].matched2.mean())) for c in CONDS})
    # 라벨 칸이 후보 GT 에 없으면(이론상 0) 원인 보고
    M["match"]["label_slots_not_in_cand"] = int(st.n_label.sum() - len(lab))

    md.append("### 짝·적용 범위\n")
    mm = M["match"]
    md.append(f"- val {mm['n_samples']} 표본, 교사 칸 {mm['n_teacher_slots']} (표본당 {mm['slots_per_sample']:.2f}). "
              f"2 m 짝 {mm['matched2']} (정밀도 {mm['precision2']:.3f}), 4 m 짝 {mm['matched4']} ({mm['precision4']:.3f}).")
    md.append(f"- 짝 못 한 원인: " + ", ".join(f"{k} {v}" for k, v in sorted(rc.items(), key=lambda x: -x[1])))
    md.append(f"- 재현율: 정답 라벨 8 칸 {mm['label_in_cand']} 중 2 m {mm['recall_label8_2m']:.3f} / 4 m {mm['recall_label8_4m']:.3f}; "
              f"후보 GT 전체 {mm['n_cand_gt']} 중 2 m {mm['recall_all_2m']:.3f}. GT 속도 NaN 후보 {mm['vel_nan_cand']}.")
    md.append("\n| 클래스 | 교사 칸 | 2 m 정밀도 |\n|---|---|---|")
    for c in T.DET:
        b = mm["by_class"][c]
        md.append(f"| {c} | {b['n']} | {b['precision2']:.3f} |" if b["precision2"] is not None else f"| {c} | 0 | – |")
    md.append("\n| 조건 | 교사 칸 | 2 m 정밀도 |\n|---|---|---|")
    for c in CONDS:
        md.append(f"| {COND_KO[c]} | {mm['by_cond'][c]['n']} | {mm['by_cond'][c]['precision2']:.3f} |")

    # ------------------------------------------------ M2 거리
    def dist_block(d, tag="t"):
        out = {}
        rt = np.hypot(d[f"{tag}_x"], d[f"{tag}_y"]).to_numpy(float)
        sc = d.scene.to_numpy()
        out["n"] = int(len(d))
        out["T_vs_GT_abs"] = ci(np.abs(rt - d.r_gt), sc)
        out["T_vs_GT_signed"] = ci(rt - d.r_gt, sc)
        out["T_vs_GT_rel"] = ci(np.abs(rt - d.r_gt) / d.r_gt, sc)
        out["T_vs_Lmin_abs"] = ci(np.abs(rt - d.r_lidar_min), sc)
        out["T_vs_Lcen_abs"] = ci(np.abs(rt - d.r_lidar_cen), sc)
        out["T_vs_Lmin_signed"] = ci(rt - d.r_lidar_min, sc)
        out["GT_minus_Lmin"] = ci(d.r_gt - d.r_lidar_min, sc)
        out["GT_minus_Lcen"] = ci(d.r_gt - d.r_lidar_cen, sc)
        out["Lcen_vs_GT_abs"] = ci(np.abs(d.r_lidar_cen - d.r_gt), sc)
        out["T_bev_pos_err"] = ci(np.hypot(d[f"{tag}_x"] - d.x, d[f"{tag}_y"] - d.y), sc)
        for m in MODELS:
            arr = np.stack([np.abs(np.hypot(d[f"{m}_s{k}_x"], d[f"{m}_s{k}_y"]) - d.r_gt) for k in T.SEEDS], 0)
            ok = d[f"{m}_all"].to_numpy()
            v = np.where(ok, arr.mean(0), np.nan)
            out[f"{m}_vs_GT_abs"] = ci(v, sc)
        return out

    D = gt[gt.t_idx >= 0]
    M["dist"] = dict(all=dist_block(D), gate4=dist_block(gt[gt.t4_idx >= 0], "t4"),
                     common=dist_block(D[D.all_models]),
                     by_bin={str(b): dist_block(D[D.bin == b]) for b in D.bin.cat.categories},
                     by_class={c: dist_block(D[D.name == c]) for c in T.DET if (D.name == c).sum() >= 30},
                     by_cond={c: dist_block(D[D.cond == c]) for c in CONDS})
    md.append("\n### 거리(깊이) — 교사 2 m 짝 물체, m, 평균 [장면 붓스트랩 95 %]\n")
    md.append("| 구간 | n | \\|r_T − r_GT\\| | r_T − r_GT(부호) | \\|r_T − r_L,min\\| | \\|r_T − r_L,cen\\| | r_GT − r_L,min | r_GT − r_L,cen | 교사 BEV 위치 오차 | 언어 최종(본문) \\|r_M − r_GT\\| | 언어+DN(대기) | LiDAR 토큰 | 레이더 토큰 |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    def drow(name, b):
        return (f"| {name} | {b['n']} | {fmt(b['T_vs_GT_abs'])} | {fmt(b['T_vs_GT_signed'])} | {fmt(b['T_vs_Lmin_abs'])} | "
                f"{fmt(b['T_vs_Lcen_abs'])} | {fmt(b['GT_minus_Lmin'])} | {fmt(b['GT_minus_Lcen'])} | {fmt(b['T_bev_pos_err'])} | "
                f"{fmt(b['lang_vs_GT_abs'])} | {fmt(b['lang_dn_vs_GT_abs'])} | {fmt(b['lidar_tok_vs_GT_abs'])} | {fmt(b['radar_tok_vs_GT_abs'])} |")
    md.append(drow("전체(2 m)", M["dist"]["all"]))
    md.append(drow("전체(4 m 문)", M["dist"]["gate4"]))
    for b, v in M["dist"]["by_bin"].items():
        md.append(drow(b + " m", v))
    for c, v in M["dist"]["by_cond"].items():
        md.append(drow(COND_KO[c], v))
    md.append("\n| 클래스 | n | \\|r_T − r_GT\\| | 상대 오차 | \\|r_T − r_L,cen\\| | 언어 최종(본문) \\|r_M − r_GT\\| | 언어+DN(대기) |\n|---|---|---|---|---|---|---|")
    for c, v in M["dist"]["by_class"].items():
        md.append(f"| {c} | {v['n']} | {fmt(v['T_vs_GT_abs'])} | {fmt(v['T_vs_GT_rel'], 3)} | {fmt(v['T_vs_Lcen_abs'])} | {fmt(v['lang_vs_GT_abs'])} | {fmt(v['lang_dn_vs_GT_abs'])} |")

    # ------------------------------------------------ M4 속도
    V = D[D.vel_ok].copy()
    tvx, tvy = teacher_vel(V)
    qx, qy, qs = label_vel(V)
    V["t_vx"], V["t_vy"] = tvx, tvy
    V["q_vx"], V["q_vy"], V["q_s"] = qx, qy, qs
    M["vel_excluded_teacher_na"] = int((V.t_motion == "na").sum())

    def vel_block(d):
        sc = d.scene.to_numpy()
        out = dict(n=int(len(d)), n_moving=int(d.mov_gt.sum()))
        nv = ~d.name.isin(T.NO_VEL).to_numpy()
        out["teacher_speed"] = ci(np.abs(d.t_speed - d.spd_gt), sc)
        out["teacher_ave"] = ci(np.where(nv, np.hypot(d.t_vx - d.vx, d.t_vy - d.vy), np.nan), sc)
        out["label_ave"] = ci(np.where(nv, np.hypot(d.q_vx - d.vx, d.q_vy - d.vy), np.nan), sc)
        out["label_speed"] = ci(np.abs(d.q_s - d.spd_gt), sc)
        for m in MODELS:
            ok = d[f"{m}_all"].to_numpy()
            sp = np.stack([np.abs(np.hypot(d[f"{m}_s{k}_vx"], d[f"{m}_s{k}_vy"]) - d.spd_gt) for k in T.SEEDS])
            ve = np.stack([np.hypot(d[f"{m}_s{k}_vx"] - d.vx, d[f"{m}_s{k}_vy"] - d.vy) for k in T.SEEDS])
            out[f"{m}_speed"] = ci(np.where(ok, sp.mean(0), np.nan), sc)
            out[f"{m}_ave"] = ci(np.where(ok & nv, ve.mean(0), np.nan), sc)
            seeds = [float(np.nanmean(np.where(ok & nv, ve[k], np.nan))) for k in range(3)]
            out[f"{m}_ave_seed_sd"] = float(np.std(seeds, ddof=1)) if np.isfinite(seeds).all() else None
        # 클래스 평균 mAVE 유사(cone·barrier 제외)
        def mave(err):
            vals = []
            for c in T.DET:
                if c in T.NO_VEL:
                    continue
                s = (d.name == c).to_numpy() & np.isfinite(err)
                if s.sum() >= 10:
                    vals.append(float(np.mean(err[s])))
            return float(np.mean(vals)) if vals else None
        out["teacher_mAVE"] = mave(np.hypot(d.t_vx - d.vx, d.t_vy - d.vy).to_numpy(float))
        out["label_mAVE"] = mave(np.hypot(d.q_vx - d.vx, d.q_vy - d.vy).to_numpy(float))
        for m in MODELS:
            ok = d[f"{m}_all"].to_numpy()
            ve = np.stack([np.hypot(d[f"{m}_s{k}_vx"] - d.vx, d[f"{m}_s{k}_vy"] - d.vy) for k in T.SEEDS]).mean(0)
            out[f"{m}_mAVE"] = mave(np.where(ok, ve, np.nan))
        return out

    C = V[V.all_models]
    M["vel"] = dict(common=vel_block(C), common_moving=vel_block(C[C.mov_gt]), common_static=vel_block(C[~C.mov_gt]),
                    own=vel_block(V),
                    by_bin={str(b): vel_block(C[C.bin == b]) for b in C.bin.cat.categories},
                    by_cond={c: vel_block(C[C.cond == c]) for c in CONDS})
    md.append(f"\n### 속도 — 교사 2 m 짝 ∩ GT 속도 유한 ∩ 12 개 모델 실행 모두 짝(공통 집합), m/s\n")
    md.append(f"교사 운동 칸 <na> 로 빠진 물체 {M['vel_excluded_teacher_na']}. 모델 = 3 시드 물체별 평균(괄호 밖 ± = 시드 표준편차의 AVE).\n")
    md.append("| 집합 | n (이동) | 지표 | 교사 | 라벨(양자화 바닥) | 언어+DN(대기) | 언어 최종(본문) | LiDAR 토큰 | 레이더 토큰 |\n|---|---|---|---|---|---|---|---|---|")

    def vrows(name, b):
        rows = []
        rows.append(f"| {name} | {b['n']} ({b['n_moving']}) | 속력 오차 | {fmt(b['teacher_speed'])} | {fmt(b['label_speed'])} | "
                    + " | ".join(fmt(b[f'{m}_speed']) for m in MODELS) + " |")
        rows.append(f"| | | AVE ‖v−v*‖ | {fmt(b['teacher_ave'])} | {fmt(b['label_ave'])} | "
                    + " | ".join(fmt(b[f'{m}_ave']) + (f" ±{b[f'{m}_ave_seed_sd']:.3f}" if b[f'{m}_ave_seed_sd'] is not None else "") for m in MODELS) + " |")
        f3 = lambda x: "–" if x is None else f"{x:.3f}"  # noqa: E731
        rows.append(f"| | | 클래스 평균 mAVE 유사 | {f3(b['teacher_mAVE'])} | {f3(b['label_mAVE'])} | "
                    + " | ".join(f3(b[f'{m}_mAVE']) for m in MODELS) + " |")
        return rows
    md += vrows("공통 전체", M["vel"]["common"])
    md += vrows("공통·GT 이동", M["vel"]["common_moving"])
    md += vrows("공통·GT 정지", M["vel"]["common_static"])
    for c in CONDS:
        md += vrows(f"공통·{COND_KO[c]}", M["vel"]["by_cond"][c])
    for b, v in M["vel"]["by_bin"].items():
        md += vrows(f"공통·{b} m", v)
    md += vrows("교사 짝 전체(모델은 각자 짝)", M["vel"]["own"])

    # ------------------------------------------------ M5 레이더(시선 속도)
    R_ = V[V.n_radar > 0].copy()
    ux, uy = R_.radar_ux.to_numpy(), R_.radar_uy.to_numpy()
    R_["vr_gt"] = R_.vx * ux + R_.vy * uy
    R_["vr_t"] = R_.t_vx * ux + R_.t_vy * uy
    for r in T.RUNS:
        R_[f"vr_{r}"] = R_[f"{r}_vx"] * ux + R_[f"{r}_vy"] * uy

    def radar_block(d):
        sc = d.scene.to_numpy()
        out = dict(n=int(len(d)), n_moving=int(d.mov_gt.sum()))
        out["radar"] = ci(np.abs(d.radar_vr - d.vr_gt), sc)
        out["teacher"] = ci(np.abs(d.vr_t - d.vr_gt), sc)
        out["teacher_vs_radar"] = ci(np.abs(d.vr_t - d.radar_vr), sc)
        out["los_cos_median"] = float(np.nanmedian(d.radar_los_cos)) if len(d) else None
        out["n_pts_median"] = float(d.n_radar.median()) if len(d) else None
        for m in MODELS:
            ok = d[f"{m}_all"].to_numpy()
            e = np.stack([np.abs(d[f"vr_{m}_s{k}"] - d.vr_gt) for k in T.SEEDS]).mean(0)
            out[m] = ci(np.where(ok, e, np.nan), sc)
        return out
    RC = R_[R_.all_models]
    M["radar"] = dict(coverage_teacher_matched=float((V.n_radar > 0).mean()), n_with_radar=int(len(R_)),
                      coverage_by_bin={str(b): float((V[V.bin == b].n_radar > 0).mean()) for b in V.bin.cat.categories if (V.bin == b).any()},
                      common=radar_block(RC), common_moving=radar_block(RC[RC.mov_gt]), common_static=radar_block(RC[~RC.mov_gt]),
                      by_cond={c: radar_block(RC[RC.cond == c]) for c in CONDS})
    md.append("\n### 레이더 시선 속도 — 공통 집합 ∩ 레이더 점 ≥ 1, |v_r(X) − v_r(GT)| m/s\n")
    md.append(f"레이더 점이 있는 교사 짝 물체 비율 {M['radar']['coverage_teacher_matched']:.3f} (거리 구간별 "
              + ", ".join(f"{k} {v:.2f}" for k, v in M['radar']['coverage_by_bin'].items()) + ").\n")
    md.append("| 집합 | n (이동) | 레이더 실측 | 교사 | 언어+DN(대기) | 언어 최종(본문) | LiDAR 토큰 | 레이더 토큰 | \\|교사 − 레이더\\| | 시선 \\|cos\\| 중앙값 |\n|---|---|---|---|---|---|---|---|---|---|")

    def rrow(name, b):
        return (f"| {name} | {b['n']} ({b['n_moving']}) | {fmt(b['radar'])} | {fmt(b['teacher'])} | "
                + " | ".join(fmt(b[m]) for m in MODELS) + f" | {fmt(b['teacher_vs_radar'])} | {b['los_cos_median'] if b['los_cos_median'] is None else round(b['los_cos_median'], 3)} |")
    md.append(rrow("전체", M["radar"]["common"]))
    md.append(rrow("GT 이동", M["radar"]["common_moving"]))
    md.append(rrow("GT 정지", M["radar"]["common_static"]))
    for c in CONDS:
        md.append(rrow(COND_KO[c], M["radar"]["by_cond"][c]))

    # ------------------------------------------------ M6 동적/정적
    def cls_block(pred, gtm, sc):
        pred = np.asarray(pred, bool); gtm = np.asarray(gtm, bool)
        tp = int((pred & gtm).sum()); fp = int((pred & ~gtm).sum()); fn = int((~pred & gtm).sum()); tn = int((~pred & ~gtm).sum())
        acc = ci((pred == gtm).astype(float), sc)
        rec = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
        return dict(acc=acc, recall_moving=rec, precision_moving=prec, specificity=spec, balanced_acc=(rec + spec) / 2,
                    confusion=dict(tp=tp, fp=fp, fn=fn, tn=tn))

    def dyn_block(d, with_radar=False):
        sc = d.scene.to_numpy(); g = d.mov_gt.to_numpy()
        out = dict(n=int(len(d)), n_moving=int(g.sum()))
        out["teacher"] = cls_block(d.t_motion == "moving", g, sc)
        for m in MODELS:
            # 다수결(3 시드)
            votes = np.stack([np.hypot(d[f"{m}_s{k}_vx"], d[f"{m}_s{k}_vy"]) >= T.MOVE_TH for k in T.SEEDS]).sum(0)
            out[m] = cls_block(votes >= 2, g, sc)
            out[m + "_per_seed_bacc"] = [cls_block(np.hypot(d[f"{m}_s{k}_vx"], d[f"{m}_s{k}_vy"]) >= T.MOVE_TH, g, sc)["balanced_acc"] for k in T.SEEDS]
        if with_radar:
            out["radar"] = cls_block(np.abs(d.radar_vr) >= T.MOVE_TH, g, sc)
        return out
    M["dyn"] = dict(common=dyn_block(C), radar_subset=dyn_block(RC, True),
                    by_cond={c: dyn_block(C[C.cond == c]) for c in CONDS},
                    by_bin={str(b): dyn_block(C[C.bin == b]) for b in C.bin.cat.categories if (C.bin == b).sum() > 0})
    md.append("\n### 동적/정적 분류 (GT 이동 = ‖v*‖ ≥ 0.5 m/s) — 공통 집합; 모델 = 3 시드 다수결\n")
    md.append("| 집합 | n (이동) | 지표 | 교사 | 언어+DN(대기) | 언어 최종(본문) | LiDAR 토큰 | 레이더 토큰 | 레이더 실측(\\|v_r\\|≥0.5) |\n|---|---|---|---|---|---|---|---|---|")

    def dyrows(name, b):
        keys = ["teacher"] + MODELS + (["radar"] if "radar" in b else [])
        cells = lambda f: " | ".join(f(b[k]) for k in keys) + (" | –" if "radar" not in b else "")  # noqa: E731
        return [f"| {name} | {b['n']} ({b['n_moving']}) | 정확도 | " + cells(lambda x: fmt(x["acc"], 3)) + " |",
                "| | | 균형 정확도 | " + cells(lambda x: f"{x['balanced_acc']:.3f}") + " |",
                "| | | 이동 재현율 / 정밀도 | " + cells(lambda x: f"{x['recall_moving']:.3f} / {x['precision_moving']:.3f}") + " |"]
    md += dyrows("공통 전체", M["dyn"]["common"])
    md += dyrows("공통 ∩ 레이더 관측", M["dyn"]["radar_subset"])
    for c in CONDS:
        md += dyrows(f"공통·{COND_KO[c]}", M["dyn"]["by_cond"][c])

    # ------------------------------------------------ M7 변위
    F_ = C[C.fut_ok & np.isfinite(C.t_dx3)].copy()

    def disp_block(d):
        sc = d.scene.to_numpy(); out = dict(n=int(len(d)))
        for k in (1, 2, 3):
            gx, gy = d[f"dx{k}"], d[f"dy{k}"]
            out[f"teacher_{k}"] = ci(np.hypot(d[f"t_dx{k}"] - gx, d[f"t_dy{k}"] - gy), sc)
            out[f"teacher_cv_{k}"] = ci(np.hypot(d.t_vx * k - gx, d.t_vy * k - gy), sc)
            out[f"oracle_cv_{k}"] = ci(np.hypot(d.vx * k - gx, d.vy * k - gy), sc)
            out[f"zero_{k}"] = ci(np.hypot(gx, gy), sc)
            out[f"teacher_minus_cv_{k}"] = ci(np.hypot(d[f"t_dx{k}"] - gx, d[f"t_dy{k}"] - gy) - np.hypot(d.t_vx * k - gx, d.t_vy * k - gy), sc)
            for m in MODELS:
                e = np.stack([np.hypot(d[f"{m}_s{s}_vx"] * k - gx, d[f"{m}_s{s}_vy"] * k - gy) for s in T.SEEDS]).mean(0)
                out[f"{m}_cv_{k}"] = ci(e, sc)
        return out
    M["disp"] = dict(all=disp_block(F_), moving=disp_block(F_[F_.mov_gt]), static=disp_block(F_[~F_.mov_gt]))
    md.append("\n### 1/2/3 s 변위 오차 ‖d̂_k − d*_k‖ (m) — 공통 집합 ∩ GT 미래 3 s 완전 (현재 위치 오차 제외)\n")
    md.append("| 집합 | n | k | 교사 답 | 교사 자신 등속 | 오라클 등속(v*) | 언어+DN(대기) 등속 | 언어 최종(본문) 등속 | LiDAR 토큰 등속 | 레이더 토큰 등속 | 정지(0) | 교사 답 − 자신 등속 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    for nm, key in (("전체", "all"), ("GT 이동", "moving"), ("GT 정지", "static")):
        b = M["disp"][key]
        for k in (1, 2, 3):
            md.append(f"| {nm if k == 1 else ''} | {b['n'] if k == 1 else ''} | {k} s | {fmt(b[f'teacher_{k}'])} | {fmt(b[f'teacher_cv_{k}'])} | "
                      f"{fmt(b[f'oracle_cv_{k}'])} | " + " | ".join(fmt(b[f'{m}_cv_{k}']) for m in MODELS)
                      + f" | {fmt(b[f'zero_{k}'])} | {fmt(b[f'teacher_minus_cv_{k}'])} |")
    # ------------------------------------------------ 사후 보충(§9 기록): 문 없는 최근접 같은 클래스 교사 칸(라벨 8 칸 GT 기준)
    L = gt[gt.in_label8][["token", "scene", "name", "x", "y", "r_gt"]].reset_index(drop=True)
    L["gid"] = np.arange(len(L))
    J = L.merge(tt[["token", "name", "x", "y"]].rename(columns={"x": "tx", "y": "ty"}), on=["token", "name"], how="left")
    J["e"] = np.hypot(J.tx - J.x, J.ty - J.y)
    J = J.sort_values("e").groupby("gid").head(1).set_index("gid").reindex(L.gid)
    has = np.isfinite(J.e.to_numpy())
    dr = np.abs(np.hypot(J.tx, J.ty) - J.r_gt).to_numpy()
    M["posthoc_ungated"] = dict(n_label=int(len(L)), frac_with_same_class_slot=float(has.mean()),
                                bev_err_median=float(np.nanmedian(J.e)), bev_err_mean=ci(J.e.to_numpy(), L.scene.to_numpy()),
                                dr_median=float(np.nanmedian(dr)), dr_mean=ci(dr, L.scene.to_numpy()),
                                by_bin={b: dict(n=int(((L.r_gt >= lo) & (L.r_gt < hi) & has).sum()),
                                                dr_median=float(np.nanmedian(dr[(L.r_gt >= lo) & (L.r_gt < hi)])),
                                                bev_median=float(np.nanmedian(J.e.to_numpy()[(L.r_gt >= lo) & (L.r_gt < hi)])))
                                        for b, (lo, hi) in zip(["0–10", "10–20", "20–30", "30–50", "50+"], T.DIST_BINS)})
    ph = M["posthoc_ungated"]
    md.append("\n### (사후 보충) 문 없는 거리 오차 — 정답 라벨 8 칸 GT 마다 같은 클래스 교사 칸 중 최근접\n")
    md.append(f"- 라벨 칸 {ph['n_label']}, 같은 클래스 교사 칸이 하나라도 있는 비율 {ph['frac_with_same_class_slot']:.3f}. "
              f"BEV 위치 오차 중앙값 {ph['bev_err_median']:.2f} m (평균 {fmt(ph['bev_err_mean'])}), |r_T − r_GT| 중앙값 {ph['dr_median']:.2f} m (평균 {fmt(ph['dr_mean'])}).")
    md.append("\n| GT 거리 | n | \\|r_T − r_GT\\| 중앙값 | BEV 오차 중앙값 |\n|---|---|---|---|")
    for b, v in ph["by_bin"].items():
        md.append(f"| {b} m | {v['n']} | {v['dr_median']:.2f} | {v['bev_median']:.2f} |")
    M["sets"] = dict(teacher_matched=int(len(D)), vel_ok=int(len(V)), common=int(len(C)), common_with_radar=int(len(RC)),
                     disp=int(len(F_)), common_by_cond={c: dict(n=int((C.cond == c).sum()), scenes=int(C[C.cond == c].scene.nunique())) for c in CONDS},
                     model_matched_of_teacher_set={m: float(V[f"{m}_all"].mean()) for m in MODELS})
    md.insert(0, "집합 크기: " + json.dumps(M["sets"], ensure_ascii=False) + "\n")
    json.dump(M, open(os.path.join(T.OUT_DIR, "metrics.json"), "w"), indent=1, ensure_ascii=False, default=float)
    open(os.path.join(T.OUT_DIR, "tables.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
