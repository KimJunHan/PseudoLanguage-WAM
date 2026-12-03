# 신규 사본(2026-12-03 22시대): tools/teacher_geom_calib/final.py 무수정 복사 — v4H reghead 입력용 보정(사전 등록 c2_final_v4h 추가 등록 A1). 경로는 같은 폴더 tgc_common.py 가 정한다.
# 신규(2026-12-01): 선택 고정(selection.json) → train 전체 적합 → val 1 회 측정 + 보정 npz 작성(사전 등록 §1·§6).
#   val GT 는 이 스크립트의 측정에만 쓴다. 같은 출력이 이미 있으면 멈춘다(val 재측정 방지).
#   사용: PYTHONPATH=. OMP_NUM_THREADS=8 python tools/teacher_geom_calib/final.py
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import methods as M  # noqa: E402
import tgc_common as G  # noqa: E402
import tracks as TR  # noqa: E402

T0 = time.time()
VAL_JSON = os.path.join(G.OUT, "val_once.json")
DRY = os.environ.get("TGC_DRY") == "1"   # 시운전: train 겹 1 을 가짜 val 로, val 은 읽지 않음, 출력은 dry_ 경로
if DRY:
    VAL_JSON = os.path.join(G.OUT, "dry_val_once.json")
    G.GEOM_OUT = os.path.join(G.OUT, "dry_teacher_geom_calib.npz")


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def parse_vkey(k):
    p = k.split("_")
    return float(p[1][1:]), p[2], int(p[3][1:])


def boot_ap(p0, p1, y, scenes, n=1000, seed=20261201):
    us, inv = np.unique(scenes, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(us))]
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(us), len(us))])
        d.append(G.average_precision(p1[idx], y[idx]) - G.average_precision(p0[idx], y[idx]))
    return dict(delta=G.average_precision(p1, y) - G.average_precision(p0, y), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


def main():
    if os.path.exists(VAL_JSON) or os.path.exists(G.GEOM_OUT):
        raise RuntimeError("val 1 회 측정 출력이 이미 있음 — 재실행 금지(사전 등록 §6)")
    sel = json.load(open(os.path.join(G.OUT, "selection.json")))
    S = pd.read_pickle(G.SLOTS).reset_index(drop=True); F = pd.read_pickle(G.FRAMES)   # 자체 생성 표
    if DRY:
        import hashlib
        S = S[S.split == "train"].reset_index(drop=True); F = F[F.split == "train"].reset_index(drop=True)
        pv = S.fold == 1
        S.loc[pv, "split"] = "val"; S.loc[pv, "fold"] = -1
        S.loc[~pv, "fold"] = [int(hashlib.sha1(x.encode()).hexdigest()[-2], 16) % 2 for x in S.scene[~pv]]
    tr_all = (S.split == "train").to_numpy(); va = (S.split == "val").to_numpy(); fold = S.fold.to_numpy()
    E = (S.m2 & np.isfinite(S.g2vx) & np.isfinite(S.g2vy)).to_numpy()
    # ------------------------------------------------ 궤적(교사 출력만, train·val 각자 장면)
    g4, p4, W4 = parse_vkey(sel["V4"]); g5, p5, W5 = parse_vkey(sel["V5"])
    gg4, gp4, gW4 = parse_vkey(sel["GV4"]); gg5, gp5, gW5 = parse_vkey(sel["GV5"])
    L = sel["A_link"]
    links = {}
    for g, p in {(g4, p4), (g5, p5), (gg4, gp4), (gg5, gp5), (L["gate"], L["pred"])}:
        links[(g, p)] = TR.link(S, F, g, p)
    def trk(g, p, W, causal):
        prev, cost = links[(g, p)]
        o = TR.track_fit(S, F, prev, W, causal); o["prev_cost"] = np.where(prev >= 0, cost, -1.0); return o
    T4 = trk(g4, p4, W4, True); T5 = trk(g5, p5, W5, False); TA = trk(L["gate"], L["pred"], 3, True)
    GT4 = trk(gg4, gp4, gW4, True); GT5 = trk(gg5, gp5, gW5, False)
    log("궤적", sel["V4"], sel["V5"])
    # ------------------------------------------------ 적합 도우미: 적합 마스크 → 전체 칸 예측
    def fit_apply(fit_mask, fitter):
        """train 칸은 교차 적합(다른 겹 모델), val 칸은 train 전체 모델."""
        out = fitter(fit_mask & tr_all, va)
        res = {}
        for f in (0, 1):
            res[f] = fitter(fit_mask & tr_all & (fold == 1 - f), tr_all & (fold == f))
        return out, res

    def vel_fitter(C, use_tr, gated):
        fit = M.fit_fusion_gated if gated else M.fit_fusion
        app = M.apply_fusion_gated if gated else M.apply_fusion
        def f(fm, am):
            mdl = fit(S[fm], {k: v[fm] for k, v in C.items()}, use_tr)
            return app(S[am], {k: v[am] for k, v in C.items()}, use_tr, mdl), mdl
        return f

    VEL = {}
    for name, C, use_tr, gated in (("V3", M.components(S), False, False), ("V4", M.components(S, T4), True, False),
                                   ("V5", M.components(S, T5), True, False), ("GV3", M.components(S), False, True),
                                   ("GV4", M.components(S, GT4), True, True), ("GV5", M.components(S, GT5), True, True)):
        v = np.full((len(S), 2), np.nan)
        (vv, mdl), oof = fit_apply(E, vel_fitter(C, use_tr, gated))
        v[va] = vv
        for f in (0, 1):
            v[tr_all & (fold == f)] = oof[f][0]
        VEL[name] = v; VEL[name + "_model"] = mdl
    log("속도 적합")
    # 확신도
    y = S.m2.to_numpy(float)
    kind_tag = sel["A1"].split("_")
    X, cols = M.features(S, TA) if kind_tag[0] == "temp" else M.features(S)
    kind = kind_tag[1]; hp = dict(sel_hp(sel["A1"]))
    def conf_fitter(fm, am):
        c = M.make_clf(kind, hp); c.fit(X[fm], y[fm]); return c.predict_proba(X[am])[:, 1]
    conf = np.full(len(S), np.nan)
    conf[va] = conf_fitter(tr_all, va)
    for f in (0, 1):
        conf[tr_all & (fold == f)] = conf_fitter(tr_all & (fold == 1 - f), tr_all & (fold == f))
    tab = M.fit_table(S[tr_all]); conf_tab = M.apply_table(S, tab)
    log("확신도 적합", sel["A1"])
    # 위치
    px0 = S.x.to_numpy(float); py0 = S.y.to_numpy(float)
    sm = TA["n_pts"] >= 3
    base = dict(P0=(px0, py0, False), P1=(px0, py0, True), P2=(np.where(sm, TA["sx"], px0), np.where(sm, TA["sy"], py0), False))
    base["P3"] = (base["P2"][0], base["P2"][1], True)
    bx, by, ub = base[sel["A2"]]
    qx, qy = bx.copy(), by.copy()
    if ub:
        b = M.fit_bias(S[tr_all], bx[tr_all], by[tr_all]); qx[va], qy[va] = M.apply_bias(S[va], bx[va], by[va], b)
        for f in (0, 1):
            m = tr_all & (fold == f); bf = M.fit_bias(S[tr_all & (fold == 1 - f)], bx[tr_all & (fold == 1 - f)], by[tr_all & (fold == 1 - f)])
            qx[m], qy[m] = M.apply_bias(S[m], bx[m], by[m], bf)
    # ------------------------------------------------ val 1 회 측정
    V = S[va]; sc = V.scene.to_numpy()
    out = dict(selection={k: v for k, v in sel.items() if k != "feature_cols"}, n_val_slots=int(va.sum()))
    ev = va & E; Ve = S[ev]
    tv = Ve[["tvx", "tvy"]].to_numpy(float)
    out["vel"] = {"V0_text": G.vel_metrics(tv[:, 0], tv[:, 1], Ve.g2vx, Ve.g2vy, Ve.name)}
    e0 = np.hypot(tv[:, 0] - Ve.g2vx, tv[:, 1] - Ve.g2vy).to_numpy()
    nv = ~Ve.name.isin(G.NO_VEL).to_numpy()
    for name in ("V3", "V4", "V5", "GV3", "GV4", "GV5"):
        v = VEL[name][ev]
        out["vel"][name] = G.vel_metrics(v[:, 0], v[:, 1], Ve.g2vx, Ve.g2vy, Ve.name)
        e1 = np.hypot(v[:, 0] - Ve.g2vx, v[:, 1] - Ve.g2vy).to_numpy()
        out["vel"][name]["dAVE_vs_V0"] = G.scene_boot_delta(np.where(nv, e0, np.nan), np.where(nv, e1, np.nan), Ve.scene.to_numpy())
        b0 = out["vel"]["V0_text"]
        out["vel"][name]["pass_rule"] = bool(out["vel"][name]["AVE"] <= 0.9 * b0["AVE"] and out["vel"][name]["bacc_moving"] >= b0["bacc_moving"] - 0.01)
    out["vel"]["by_cond"] = {c: {n: G.vel_metrics(*(((VEL[n][ev] if n != "V0" else tv)[(Ve.cond == c).to_numpy()]).T),
                                                Ve.g2vx[Ve.cond == c], Ve.g2vy[Ve.cond == c], Ve.name[Ve.cond == c])["AVE"]
                                 for n in ("V0", "V3", "V4", "GV3", "GV4")} for c in ("day", "rain", "night")}
    yv = y[va]
    out["conf"] = dict(table_cls_range=G.conf_metrics(conf_tab[va], yv, V.token.to_numpy(), V.slot.to_numpy()),
                       selected=G.conf_metrics(conf[va], yv, V.token.to_numpy(), V.slot.to_numpy()))
    out["conf"]["dAP_vs_table"] = boot_ap(conf_tab[va], conf[va], yv, sc)
    out["conf"]["pass_rule"] = bool(out["conf"]["dAP_vs_table"]["delta"] >= 0.03 and out["conf"]["selected"]["ECE"] <= 0.03)
    out["conf"]["by_cond"] = {c: G.conf_metrics(conf[va][(V.cond == c).to_numpy()], yv[(V.cond == c).to_numpy()],
                                                V.token.to_numpy()[(V.cond == c).to_numpy()], V.slot.to_numpy()[(V.cond == c).to_numpy()])
                              for c in ("day", "rain", "night")}
    m0 = M.rematch_precision(V, F, px0[va], py0[va]); m1 = M.rematch_precision(V, F, qx[va], qy[va])
    m4 = V.m4.to_numpy(bool)
    out["pos"] = dict(P0=dict(precision2=float(m0.mean()), n_match=int(m0.sum()),
                              center_err_m4set=float(np.hypot(px0[va] - V.g4x, py0[va] - V.g4y)[m4].mean())),
                      selected=dict(name=sel["A2"], precision2=float(m1.mean()), n_match=int(m1.sum()),
                                    center_err_m4set=float(np.hypot(qx[va] - V.g4x, qy[va] - V.g4y)[m4].mean()), n_smoothed=int(sm[va].sum())))
    out["pos"]["dprec"] = G.scene_boot_delta(m0.astype(float), m1.astype(float), sc)
    out["pos"]["pass_rule"] = bool(out["pos"]["dprec"]["delta"] >= 0.005)
    out["pos"]["applied_in_npz"] = bool(sel["A2_apply"])
    json.dump(out, open(VAL_JSON, "w"), indent=1, ensure_ascii=False)
    log("val 1 회", json.dumps(dict(vel={k: (v.get("AVE"), v.get("bacc_moving")) for k, v in out["vel"].items() if k != "by_cond"},
                                    conf=(out["conf"]["table_cls_range"]["AP"], out["conf"]["selected"]["AP"], out["conf"]["selected"]["ECE"]),
                                    pos=(out["pos"]["P0"]["precision2"], out["pos"]["selected"]["precision2"])), ensure_ascii=False))
    # ------------------------------------------------ npz 속도 키 규칙(§8): train 통과 기준으로만 고름
    cv = json.load(open(os.path.join(G.OUT, "crossval.json")))["vel"]
    def pick(plain, gated, plain_key, gated_key):
        ok = {n: cv[k].get("pass", False) for n, k in ((plain, plain_key), (gated, gated_key))}
        good = [n for n in (plain, gated) if ok[n]]
        if not good:
            return gated, False
        return min(good, key=lambda n: cv[plain_key if n == plain else gated_key]["AVE_mean"]), True
    npz_vel = dict(obj_vel=pick("V4", "GV4", sel["V4"], sel["GV4"]), obj_vel_bidir=pick("V5", "GV5", sel["V5"], sel["GV5"]),
                   obj_vel_notrack=pick("V3", "GV3", "V3_fused_notrack", "GV3_fused_notrack"))
    out["npz_vel_keys"] = {k: dict(method=v[0], train_pass=v[1]) for k, v in npz_vel.items()}
    json.dump(out, open(VAL_JSON, "w"), indent=1, ensure_ascii=False)
    # ------------------------------------------------ npz
    z = np.load(G.GEOM_IN)
    if DRY:
        keepz = np.isin(z["tokens"], S.token.unique())
        z = {k: z[k][keepz] for k in z.files}
    toks = z["tokens"]; ti = {t: i for i, t in enumerate(toks)}
    N = len(toks)
    r = np.array([ti[t] for t in S.token]); s = S.slot.to_numpy()
    keep = s < 8
    assert np.allclose(z["obj"][r[keep], s[keep], 0], S.x.to_numpy()[keep], atol=1e-4) and np.allclose(z["obj"][r[keep], s[keep], 1], S.y.to_numpy()[keep], atol=1e-4)
    assert z["obj_valid"].sum() == keep.sum()
    def put(vals, shape, fill):
        a = np.full((N, 8) + shape, fill, np.float32); a[r[keep], s[keep]] = np.asarray(vals)[keep].reshape((-1,) + shape); return a
    cls = np.full((N, 8), -1, np.int8); cls[r[keep], s[keep]] = [G.DET.index(n) for n in S.name.to_numpy()[keep]]
    oof = np.isin(toks, F.token[F.split == "train"].to_numpy()) if not DRY else np.isin(toks, S.token[tr_all].unique())  # 칸 0 개 표본 포함
    xy_cal = np.stack([qx, qy], 1) if sel["A2_apply"] else np.stack([px0, py0], 1)
    meta = dict(npz_vel_keys=out["npz_vel_keys"], doc="docs/teacher_geom_calib_velocity_20261201.md", created="2026-12-01", selection={k: v for k, v in sel.items() if k != "feature_cols"},
                keys=dict(obj_conf="P(2 m 같은 클래스 GT 짝) — train 칸은 장면 2 겹 교차 적합(obj_oof=True), val 은 train 전체 적합",
                          obj_conf_table="클래스×거리 구간 표 기준선(train 전체 적합)",
                          obj_vel="결합 속도(인과: 과거 프레임 교사 답만, 라이다 축 m/s, 자차 운동 보정 절대 속도 = GT gt_velocity 축)",
                          obj_vel_bidir="결합 속도(앞뒤 프레임 — 오프라인 전용, 추론 때 쓸 수 없음)",
                          obj_vel_notrack="결합 속도(텍스트+1/2/3 s 변위만, 궤적 없음)",
                          obj_vel_text="M4 텍스트 속도(na = nan)",
                          obj_xy_cal="A2 위치(사전 등록 통과 시 보정, 아니면 원본과 같음)",
                          obj_track_npts="인과 궤적 점 수(1 = 연결 없음)", obj_cls="DET 클래스 색인(−1 = 빈 칸)"),
                det_classes=G.DET)
    np.savez(G.GEOM_OUT, tokens=toks, obj=z["obj"], obj_valid=z["obj_valid"], map=z["map"], map_valid=z["map_valid"],
             obj_conf=put(conf, (), 0.0), obj_conf_table=put(conf_tab, (), 0.0), obj_vel=put(VEL[npz_vel["obj_vel"][0]], (2,), 0.0),
             obj_vel_bidir=put(VEL[npz_vel["obj_vel_bidir"][0]], (2,), 0.0), obj_vel_notrack=put(VEL[npz_vel["obj_vel_notrack"][0]], (2,), 0.0),
             obj_vel_text=put(S[["tvx", "tvy"]].to_numpy(float), (2,), np.nan), obj_xy_cal=put(xy_cal, (2,), 0.0),
             obj_track_npts=put((T4 if npz_vel["obj_vel"][0] == "V4" else GT4)["n_pts"].astype(float), (), 0.0), obj_cls=cls, obj_oof=oof,
             meta=np.array(json.dumps(meta, ensure_ascii=False)))
    log("npz", G.GEOM_OUT)


def sel_hp(name):
    p = name.split("_")[2:]
    for q in p:
        if q.startswith("C"):
            yield "C", float(q[1:])
        elif q.startswith("leaves"):
            yield "leaves", int(q[6:])
        elif q.startswith("lr"):
            yield "lr", float(q[2:])


if __name__ == "__main__":
    main()
