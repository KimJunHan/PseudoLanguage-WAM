# 수정(2026-12-03): 새 파일 — 교사 기하 토큰 vs 카메라 학생 / 센서 토큰(레이더·LiDAR) 모델 비교 표(val, CPU).
"""같은 프레임·GT 후보·클래스 일치 짝·센서 측정(exist_geom.py / student_eg.py) 결과를 한 표로 묶는다.
행 정의 = 아래 TEXT_ROWS(문법 답: exist_geom 산출 pkl 의 src·teacher 로 고름 — v4 교사는 exist_geom 에 src 를 추가한 뒤 여기 한 줄 추가)
       + MODEL_ROWS(검출 모델: student_eg.py --tag 산출, 점수 문턱별).
검출 모델 문턱: train 쪽 검출이 없어 val 조정 없이 '교사 A+B 합동 재현율(@2 m, GT 전체)과 가장 가까운 문턱'을 운전점으로 쓰고, P/R 곡선을 함께 낸다.
입력 pkl 은 모두 이 폴더의 자체 산출물.  python tools/ablation_teacher_2fold/analyze_cmp.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/ablation_teacher_2fold_20261203"
DET = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
SMALL = ["pedestrian", "bicycle", "motorcycle", "traffic_cone", "barrier"]
BINS = [("0-20", 0, 20), ("20-30", 20, 30), ("30-50", 30, 50)]
TEXT_ROWS = [("교사 A", "eg", "teacher", "A"), ("교사 B", "eg", "teacher", "B"), ("정답 토큰", "eg", "gt_tok", None)]
MODEL_ROWS = [("카메라 학생(최종, 장면 초기화)", "cam"), ("카메라+레이더 토큰", "cam_radar"), ("카메라+LiDAR 토큰", "cam_lidar")]
RNG = np.random.default_rng(20261203)


def ci(num, den, scenes, n=1000):
    num = np.asarray(num, float); den = np.asarray(den, float)
    if den.sum() == 0:
        return (np.nan, np.nan, np.nan)
    us, inv = np.unique(np.asarray(scenes), return_inverse=True)
    sn = np.bincount(inv, num, len(us)); sd = np.bincount(inv, den, len(us))
    idx = RNG.integers(0, len(us), size=(n, len(us)))
    bs = sn[idx].sum(1) / np.maximum(sd[idx].sum(1), 1e-9)
    return (num.sum() / den.sum(), np.percentile(bs, 2.5), np.percentile(bs, 97.5))


def pr(p, g):
    P = p.tp2.mean() if len(p) else np.nan
    R = g.cov2.mean() if len(g) else np.nan
    return P, R


def load_text():
    Pd = pd.read_pickle(OUT / "eg_pred.pkl"); Gd = pd.read_pickle(OUT / "eg_gt.pkl"); Pa = pd.read_pickle(OUT / "eg_pair.pkl")
    out = {}
    for name, _, src, T in TEXT_ROWS:
        f = lambda d: d[(d.split == "val") & (d.src == src) & ((d.teacher == T) if T else True)]  # noqa: E731
        p, pa = f(Pd), f(Pa)
        g = Gd[(Gd.split == "val") & (Gd.src == src)]
        if T:
            g = g[g.token.isin(set(p.token)) | g.token.isin(set(Pd[(Pd.split == "val") & (Pd.src == src) & (Pd.teacher == T)].token))]
            # 교사 T 가 답한 프레임 = 그 교사의 val 부분(빈 답 프레임 포함): 색인 기준
        out[name] = (p, g, pa)
    return out


def main():
    rows = load_text()
    # 교사 T 프레임 집합을 캐시 색인으로 정확히 고정(빈 답 프레임 포함)
    import json as _j
    tok_of = {}
    for T in "AB":
        for line in open(ROOT / f"data/nuscenes/laq_cache/_index/teacher_{T}.jsonl"):
            e = _j.loads(line)
            if e["part"].startswith("val"):
                tok_of[e["token"]] = T
    Gd = pd.read_pickle(OUT / "eg_gt.pkl")
    for name, _, src, T in TEXT_ROWS:
        if T:
            p, _, pa = rows[name]
            g = Gd[(Gd.split == "val") & (Gd.src == src) & Gd.token.map(lambda t: tok_of.get(t) == T)]
            rows[name] = (p, g, pa)
    # 교사 합동 재현율 → 운전점
    gA, gB = rows["교사 A"][1], rows["교사 B"][1]
    r_teacher = (gA.cov2.sum() + gB.cov2.sum()) / (len(gA) + len(gB))
    L = [f"# 교사 기하 토큰 vs 카메라 학생·센서 토큰 모델 (nuScenes val, 클래스 일치 2 m 짝)\n",
         f"검출 모델 운전점 = 교사 A+B 합동 재현율 {r_teacher:.3f}(@2 m, GT 전체)에 가장 가까운 점수 문턱(train 쪽 검출이 없어 val 조정 없이 이 규칙만 씀). "
         "정밀도 차이는 같은 재현율에서 읽는다.\n"]
    curves = {}
    for name, tag in MODEL_ROWS:
        fp = OUT / f"eg_student_{tag}_pred.pkl"
        if not fp.exists():
            L.append(f"- {name}: 산출물 없음({fp.name}) — 행 생략")
            continue
        P = pd.read_pickle(fp); G = pd.read_pickle(OUT / f"eg_student_{tag}_gt.pkl"); A = pd.read_pickle(OUT / f"eg_student_{tag}_pair.pkl")
        cur = []
        for th in sorted(P.th.unique()):
            p, g = P[P.th == th], G[G.th == th]
            cur.append((th, p.tp2.mean(), g.cov2.mean(), len(p) / g.token.nunique()))
        curves[name] = cur
        th = min(cur, key=lambda c: abs(c[2] - r_teacher))[0]
        rows[f"{name} @ {th:.2f}"] = (P[P.th == th], G[G.th == th], A[A.th == th])
        # 참고: 고정 문턱 0.3(nuScenes 시각화 관례)도 함께
        rows[f"{name} @ 0.30(참고)"] = (P[P.th == 0.3], G[G.th == 0.3], A[A.th == 0.3])
    names = list(rows)
    # ---- 존재
    L.append("\n## (i) 존재 @2 m — 정밀도 / 재현율(GT 전체), 괄호 = 95 % 장면 부트스트랩\n")
    L.append("| 행 | 프레임당 보고 수 | P | R | 0–20 m P / R | 20–30 m P / R | 30–50 m P / R |")
    L.append("|---|---|---|---|---|---|---|")
    S = {"existence": {}, "class": {}, "distance": {}, "radial_velocity": {}, "curves": curves, "r_teacher": r_teacher}
    for n in names:
        p, g, _ = rows[n]
        Pc = ci(p.tp2, np.ones(len(p)), p.scene); Rc = ci(g.cov2, np.ones(len(g)), g.scene)
        cells = []
        for b, lo, hi in BINS:
            pp = p[(p.r_rep >= lo) & (p.r_rep < hi)]; gg = g[(g.r_gt >= lo) & (g.r_gt < hi)]
            cells.append(f"{pr(pp, gg)[0]:.3f} / {pr(pp, gg)[1]:.3f}")
        S["existence"][n] = dict(P=Pc, R=Rc, per_frame=len(p) / max(g.token.nunique(), 1))
        L.append(f"| {n} | {len(p) / max(g.token.nunique(), 1):.1f} | {Pc[0]:.3f} [{Pc[1]:.3f}, {Pc[2]:.3f}] | {Rc[0]:.3f} [{Rc[1]:.3f}, {Rc[2]:.3f}] | " + " | ".join(cells) + " |")
    L.append("\n### 클래스별 @2 m (P / R)\n")
    L.append("| 클래스 | " + " | ".join(names) + " |"); L.append("|---|" + "---|" * len(names))
    for c in DET:
        cells = []
        for n in names:
            p, g, _ = rows[n]
            P_, R_ = pr(p[p.name == c], g[g.name == c]); S["class"].setdefault(n, {})[c] = (P_, R_)
            cells.append(f"{P_:.2f} / {R_:.2f}")
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    # ---- 거리·속도 (각 행 자기 짝 전체)
    def dstat(e, sc):
        e = np.asarray(e, float); ok = np.isfinite(e)
        if ok.sum() == 0:
            return None
        a = np.abs(e[ok]); m = ci(a, np.ones(len(a)), np.asarray(sc)[ok])
        return dict(n=int(ok.sum()), bias=float(e[ok].mean()), mae=m, p90=float(np.percentile(a, 90)), le1=float((a <= 1).mean()))

    fm = lambda s: "–" if s is None else f"{s['mae'][0]:.2f} [{s['mae'][1]:.2f}, {s['mae'][2]:.2f}] (n {s['n']})"  # noqa: E731
    L.append("\n## (ii) 짝 물체 기하 오차 — 거리 = |r_보고 − r_LiDAR| (상자 안 비지면 LiDAR 점 거리 중앙값), 시선 속도 = |v_r,보고 − v_r,레이더| (m, m/s)\n")
    L.append("각 행은 자기 짝 물체 전체에서 잰다(행마다 물체 집합이 다르다 — 공통 물체 비교는 아래 (iii)).\n")
    L.append("| 행 | 거리 MAE 전체 | 거리 MAE 작은 물체 | 시선 속도 MAE 정지(GT) | 시선 속도 MAE 이동(GT) |")
    L.append("|---|---|---|---|---|")
    for n in names:
        _, _, a = rows[n]
        dl = a[a.n_l >= 3]; vr = a[(a.n_r >= 1) & np.isfinite(a.vr_rep)]
        s = [dstat(dl.r_rep - dl.r_L_med, dl.scene), dstat((dl.r_rep - dl.r_L_med)[dl.name.isin(SMALL)], dl.scene[dl.name.isin(SMALL)]),
             dstat((vr.vr_rep - vr.vr_radar)[~vr.moving], vr.scene[~vr.moving]), dstat((vr.vr_rep - vr.vr_radar)[vr.moving], vr.scene[vr.moving])]
        S["distance"][n] = s[:2]; S["radial_velocity"][n] = s[2:]
        L.append(f"| {n} | " + " | ".join(fm(x) for x in s) + " |")
    # ---- (iii) 공통 물체: 교사(A 또는 B)와 검출 모델이 모두 짝지은 같은 GT 물체
    L.append("\n## (iii) 공통 물체 비교 — 교사와 모델이 둘 다 맞힌 같은 GT 물체(키 = 프레임·클래스·GT 거리)에서 오차\n")
    L.append("| 모델 행 | 공통 n(거리) | 거리 MAE 교사 / 모델 | 작은 물체 거리 MAE 교사 / 모델 | 공통 n(속도) | 시선 속도 MAE 이동 교사 / 모델 | 정지 교사 / 모델 |")
    L.append("|---|---|---|---|---|---|---|")
    ta = pd.concat([rows["교사 A"][2], rows["교사 B"][2]])
    ta = ta.assign(key=ta.token + "|" + ta.name + "|" + ta.r_gt.round(4).astype(str))
    for n in names:
        if n in ("교사 A", "교사 B", "정답 토큰"):
            continue
        a = rows[n][2]; a = a.assign(key=a.token + "|" + a.name + "|" + a.r_gt.round(4).astype(str))
        m = ta.merge(a[["key", "r_rep", "vr_rep"]], on="key", suffixes=("_t", "_m"))
        dl = m[m.n_l >= 3]; sm = dl[dl.name.isin(SMALL)]
        vr = m[(m.n_r >= 1) & np.isfinite(m.vr_rep_t) & np.isfinite(m.vr_rep_m)]
        mae = lambda x: float(np.nanmean(np.abs(x))) if len(x) else np.nan  # noqa: E731
        L.append(f"| {n} | {len(dl)} | {mae(dl.r_rep_t - dl.r_L_med):.2f} / {mae(dl.r_rep_m - dl.r_L_med):.2f} | "
                 f"{mae(sm.r_rep_t - sm.r_L_med):.2f} / {mae(sm.r_rep_m - sm.r_L_med):.2f} | {len(vr)} | "
                 f"{mae((vr.vr_rep_t - vr.vr_radar)[vr.moving]):.2f} / {mae((vr.vr_rep_m - vr.vr_radar)[vr.moving]):.2f} | "
                 f"{mae((vr.vr_rep_t - vr.vr_radar)[~vr.moving]):.2f} / {mae((vr.vr_rep_m - vr.vr_radar)[~vr.moving]):.2f} |")
    # ---- P/R 곡선
    L.append("\n## P/R 곡선(@2 m, GT 전체) — 문턱: P / R / 프레임당 보고 수\n")
    for n, cur in curves.items():
        L.append(f"- {n}: " + "; ".join(f"{th:.2f}: {p:.3f}/{r:.3f}/{k:.1f}" for th, p, r, k in cur))
    json.dump(S, open(OUT / "eg_cmp_summary.json", "w"), indent=1, default=float)
    open(OUT / "eg_cmp_tables.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
