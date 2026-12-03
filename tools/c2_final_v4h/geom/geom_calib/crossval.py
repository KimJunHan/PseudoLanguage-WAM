# 신규 사본(2026-12-03 22시대): tools/teacher_geom_calib/crossval.py 무수정 복사 — v4H reghead 입력용 보정(사전 등록 c2_final_v4h 추가 등록 A1). 경로는 같은 폴더 tgc_common.py 가 정한다.
# 신규(2026-12-01): train 장면 2 겹 교차 측정·선택(사전 등록 §3·§4). val 행은 읽자마자 버린다(선택에 val 없음).
#   사용: PYTHONPATH=. OMP_NUM_THREADS=8 python tools/teacher_geom_calib/crossval.py
#   출력: results/teacher_geom_calib_20261201/{crossval.json, selection.json, tracks_train.pkl}
import itertools
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import methods as M  # noqa: E402
import tgc_common as G  # noqa: E402
import tracks as TR  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def all_tracks(S, F):
    """연결 격자 g × pred, 창 W × 인과/양방향. 교사 출력만 사용."""
    out = {}
    for g, pred in itertools.product((1.5, 2.5, 3.5), ("txt", "0")):
        prev, cost = TR.link(S, F, g, pred)
        for W, causal in itertools.product((1, 2, 3), (True, False)):
            o = TR.track_fit(S, F, prev, W, causal)
            o["prev_cost"] = np.where(prev >= 0, cost, -1.0)
            out[(g, pred, W, causal)] = o
        log("tracks", g, pred)
    return out


def sub(o, m):
    return {k: v[m] for k, v in o.items()}


def main():
    S = pd.read_pickle(G.SLOTS); F = pd.read_pickle(G.FRAMES)   # 자체 생성(build_slots.py) 표
    S = S[S.split == "train"].reset_index(drop=True); F = F[F.split == "train"].reset_index(drop=True)
    assert (S.split == "train").all() and len(F) == 28130
    log("train 칸", len(S), "겹 크기", S.fold.value_counts().to_dict())
    cache = os.path.join(G.OUT, "tracks_train.pkl")
    if os.path.exists(cache):
        TRK = pickle.load(open(cache, "rb"))     # 이 스크립트가 만든 캐시
    else:
        TRK = all_tracks(S, F); pickle.dump(TRK, open(cache, "wb"))
    fold = S.fold.to_numpy()
    E = (S.m2 & np.isfinite(S.g2vx) & np.isfinite(S.g2vy)).to_numpy()
    res = dict(vel={}, conf={}, pos={})
    # ------------------------------------------------ B 속도
    base = M.components(S)

    def vel_eval(make, name):
        per = []
        for fit_f in (0, 1):
            tr = E & (fold == fit_f); te = E & (fold == 1 - fit_f)
            v = make(tr, te)
            St = S[te]
            per.append(G.vel_metrics(v[:, 0], v[:, 1], St.g2vx, St.g2vy, St.name))
        res["vel"][name] = dict(dir=per, AVE_mean=float(np.mean([p["AVE"] for p in per])))
        log("vel", name, [round(p["AVE"], 4) for p in per], [round(p["bacc_moving"], 4) for p in per])

    vel_eval(lambda tr, te: S.loc[te, ["tvx", "tvy"]].to_numpy(float), "V0_text")   # M4 텍스트(na = 결측)
    vel_eval(lambda tr, te: base["f1"][te], "V1_fut1")
    vel_eval(lambda tr, te: base["ff"][te], "V2_futfit")

    def fusion_maker(C, use_tr, gated=False):
        fit = M.fit_fusion_gated if gated else M.fit_fusion
        app = M.apply_fusion_gated if gated else M.apply_fusion
        def mk(tr, te):
            Str = S[tr]; Ste = S[te]
            Ctr = {k: v[tr] for k, v in C.items()}; Cte = {k: v[te] for k, v in C.items()}
            mdl = fit(Str, Ctr, use_tr)
            return app(Ste, Cte, use_tr, mdl)
        return mk

    # 게이트 변형(접두 G) = §8 추가: 이동 판정은 교사 운동 칸, 결합은 텍스트 이동 칸에서만
    for gp, gated in (("", False), ("G", True)):
        vel_eval(fusion_maker(base, False, gated), f"{gp}V3_fused_notrack")
        for key, o in TRK.items():
            g, pred, W, causal = key
            C = M.components(S, o)
            vel_eval(fusion_maker(C, True, gated), f"{gp}{'V4' if causal else 'V5'}_g{g}_{pred}_W{W}")
    sel = {}
    for fam in ("V4", "V5", "GV4", "GV5"):
        cands = {k: v for k, v in res["vel"].items() if k.startswith(fam)}
        best = min(cands, key=lambda k: cands[k]["AVE_mean"])
        sel[fam] = best
    for fam in ("V3_fused_notrack", sel["V4"], sel["V5"], "GV3_fused_notrack", sel["GV4"], sel["GV5"]):
        r = res["vel"][fam]; b = res["vel"]["V0_text"]
        r["pass"] = bool(all(r["dir"][i]["AVE"] <= 0.9 * b["dir"][i]["AVE"] and r["dir"][i]["bacc_moving"] >= b["dir"][i]["bacc_moving"] - 0.01 for i in (0, 1)))
    log("선택", sel)
    # A 연결 설정 = 원래 사전 등록대로 (게이트 없는) V4 선택의 (g, pred)
    k4 = sel["V4"].split("_")
    g4, pred4 = float(k4[1][1:]), k4[2]
    trkA = TRK[(g4, pred4, 3, True)]       # §8: A 시간 특징·P2 = V4 연결 설정 + W 3 인과
    # ------------------------------------------------ A1 확신도
    y = S.m2.to_numpy(float)
    Xn, _ = M.features(S); Xt, cols = M.features(S, trkA)
    tok = S.token.to_numpy(); slot = S.slot.to_numpy()

    def conf_eval(make, name):
        per = []
        for fit_f in (0, 1):
            tr = fold == fit_f; te = fold == 1 - fit_f
            p = make(tr, te)
            per.append(G.conf_metrics(p, y[te], tok[te], slot[te]))
        res["conf"][name] = dict(dir=per, logloss_mean=float(np.mean([q["logloss"] for q in per])),
                                 AP_mean=float(np.mean([q["AP"] for q in per])))
        log("conf", name, [round(q["AP"], 4) for q in per], [round(q["logloss"], 4) for q in per], [round(q["ECE"], 4) for q in per])

    conf_eval(lambda tr, te: np.full(te.sum(), y[tr].mean()), "const")
    conf_eval(lambda tr, te: M.apply_table(S[te], M.fit_table(S[tr])), "table_cls_range")
    for tag, X in (("notemp", Xn), ("temp", Xt)):
        for kind, hp in M.CLF_GRID:
            def mk(tr, te, kind=kind, hp=hp, X=X):
                c = M.make_clf(kind, hp); c.fit(X[tr], y[tr]); return c.predict_proba(X[te])[:, 1]
            conf_eval(mk, f"{tag}_{kind}_" + "_".join(f"{k}{v}" for k, v in hp.items()))
    for tag in ("notemp", "temp"):
        cands = {k: v for k, v in res["conf"].items() if k.startswith(tag + "_")}
        sel["A1_" + tag] = min(cands, key=lambda k: cands[k]["logloss_mean"])
    sel["A1"] = min((sel["A1_notemp"], sel["A1_temp"]), key=lambda k: res["conf"][k]["logloss_mean"])
    for k in (sel["A1_notemp"], sel["A1_temp"]):
        r = res["conf"][k]; b = res["conf"]["table_cls_range"]
        r["pass"] = bool(all(r["dir"][i]["AP"] - b["dir"][i]["AP"] >= 0.03 and r["dir"][i]["ECE"] <= 0.03 for i in (0, 1)))
    log("A1 선택", sel["A1"])
    # ------------------------------------------------ A2 위치
    px0 = S.x.to_numpy(float); py0 = S.y.to_numpy(float)
    sm = trkA["n_pts"] >= 3
    px2 = np.where(sm, trkA["sx"], px0); py2 = np.where(sm, trkA["sy"], py0)
    m4 = S.m4.to_numpy(bool)
    for name, (bx, by, use_bias) in dict(P0=(px0, py0, False), P1=(px0, py0, True), P2=(px2, py2, False), P3=(px2, py2, True)).items():
        per = []
        for fit_f in (0, 1):
            tr = fold == fit_f; te = fold == 1 - fit_f
            if use_bias:
                b = M.fit_bias(S[tr], bx[tr], by[tr])
                qx, qy = M.apply_bias(S[te], bx[te], by[te], b)
            else:
                qx, qy = bx[te], by[te]
            mt = M.rematch_precision(S[te], F, qx, qy)
            e4 = np.hypot(qx - S.g4x.to_numpy()[te], qy - S.g4y.to_numpy()[te])[m4[te]]
            per.append(dict(precision2=float(mt.mean()), n_match=int(mt.sum()), center_err_m4set=float(e4.mean()), n_smoothed=int(sm[te].sum())))
        res["pos"][name] = dict(dir=per)
        log("pos", name, per)
    for name in ("P1", "P2", "P3"):
        res["pos"][name]["pass"] = bool(all(res["pos"][name]["dir"][i]["precision2"] - res["pos"]["P0"]["dir"][i]["precision2"] >= 0.005 for i in (0, 1)))
    sel["A2"] = max(("P0", "P1", "P2", "P3"), key=lambda k: np.mean([d["precision2"] for d in res["pos"][k]["dir"]]))
    sel["A2_apply"] = bool(sel["A2"] != "P0" and res["pos"][sel["A2"]]["pass"])
    sel["A_link"] = dict(gate=g4, pred=pred4, W=3, causal=True)
    sel["feature_cols"] = cols
    json.dump(res, open(os.path.join(G.OUT, "crossval.json"), "w"), indent=1)
    json.dump(sel, open(os.path.join(G.OUT, "selection.json"), "w"), indent=1)
    log("완료", json.dumps({k: v for k, v in sel.items() if k != "feature_cols"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
