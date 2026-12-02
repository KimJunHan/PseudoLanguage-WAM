# 신규(2026-12-01): 학위논문 교사 기하 절 확장(사용자 12-01 "2 m 매칭 정밀도·재현율, 날씨·주야별을 교사·학생·LiDAR·레이더 토큰으로 비교").
#   기존 산출물만 읽는 CPU 사후 집계(새 추론·val 선택 없음). 짝 규칙은 이미 gt_table.pkl 에 저장된 M1(교사)·M3(모델) 짝을 그대로 쓴다.
#   정밀도 분모: 교사 = 교사 칸 전부(문법상 55 m 안), 모델 = 점수 >= 0.3·10 검출 클래스·라이다 BEV 거리 <= 55 m 예측(교사 범위와 같게).
#   재현율 분모: (a) 정답 라벨 8 칸(교사 답 형식과 같은 선택 규칙), (b) 후보 GT 전체(LiDAR 점 >= 1, 57 m 안).
#   구간 = 장면 붓스트랩 1,000 회(시드 20261201, tg_common.bootstrap_ci 와 같은 방식, 비율의 비).
# 사용: python tools/teacher_geometry_sensors/prec_recall.py  → results/teacher_geometry_sensors_20261201/prec_recall.json
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tg_common as T  # noqa: E402

R_PRED = 55.0
MODELS = ["lang", "lidar_tok", "radar_tok", "lang_dn"]


def ratio_ci(num, den, scenes, n=1000, seed=20261201):
    num = np.asarray(num, float); den = np.asarray(den, float); scenes = np.asarray(scenes)
    us, inv = np.unique(scenes, return_inverse=True)
    sn = np.bincount(inv, weights=num, minlength=len(us)); sd = np.bincount(inv, weights=den, minlength=len(us))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(us), size=(n, len(us)))
    bs = sn[idx].sum(1) / np.maximum(sd[idx].sum(1), 1)
    return [round(float(num.sum() / den.sum()), 4), round(float(np.percentile(bs, 2.5)), 4),
            round(float(np.percentile(bs, 97.5)), 4), int(den.sum())]


def main():
    g = pd.read_pickle(os.path.join(T.OUT_DIR, "gt_table.pkl"))
    tt = pd.read_pickle(os.path.join(T.OUT_DIR, "teacher_table.pkl"))
    infos = pickle.load(open(T.INFO_VAL, "rb"))["infos"]
    scene_of = {i["token"]: i["scene_token"] for i in infos}
    cond_of_scene = dict(zip(g["scene"], g["cond"]))
    cond_of_scene.update(dict(zip(tt["scene"], tt["cond"])))
    out = {"rule": "precision den: teacher slots / model preds (score>=0.3, DET, lidar BEV r<=55 m); "
                   "recall den: label-8 GT and all candidate GT; matches from gt_table.pkl (2 m)"}
    conds = {"all": None, "day": "day", "rain": "rain", "night": "night"}

    # 교사
    res = {}
    for ck, c in conds.items():
        ts = tt if c is None else tt[tt.cond == c]
        gs = g if c is None else g[g.cond == c]
        gl = gs[gs.in_label8]
        res[ck] = dict(precision=ratio_ci(ts.matched2.astype(float), np.ones(len(ts)), ts.scene),
                       recall_label8=ratio_ci((gl.t_idx >= 0).astype(float), np.ones(len(gl)), gl.scene),
                       recall_all=ratio_ci((gs.t_idx >= 0).astype(float), np.ones(len(gs)), gs.scene))
    out["teacher"] = res

    # 모델: 예측 수(정밀도 분모)를 표본별로 센다
    for m in MODELS:
        per_seed = []
        for k in T.SEEDS:
            run = f"{m}_s{k}"
            preds = pickle.load(open(os.path.join(T.OUT_DIR, "model_preds", f"{run}.pkl"), "rb"))["preds"]
            rows = []
            for info in infos:
                pr = preds.get(info["token"])
                if pr is None or len(pr["score"]) == 0:
                    rows.append((info["token"], 0)); continue
                R, t = T.lidar2global(info)
                pl = (pr["xyz"] - t) @ R
                keep = np.isin(pr["name"], T.DET) & (np.hypot(pl[:, 0], pl[:, 1]) <= R_PRED)
                rows.append((info["token"], int(keep.sum())))
            npred = pd.DataFrame(rows, columns=["token", "n"])
            npred["scene"] = npred.token.map(scene_of); npred["cond"] = npred.scene.map(cond_of_scene)
            # 짝 수(정밀도 분자): 짝은 후보 GT(57 m) 대상이므로 예측 거리 55 m 안인 짝만 센다
            ok = g[f"{run}_ok"].values
            pr_r = np.hypot(g[f"{run}_x"].values, g[f"{run}_y"].values)
            matched_in = ok & (pr_r <= R_PRED)
            seed_res = {}
            for ck, c in conds.items():
                sel = np.ones(len(g), bool) if c is None else (g.cond == c).values
                gs = g[sel]
                num = pd.Series(matched_in[sel]).groupby(gs.scene.values).sum()
                den = npred if c is None else npred[npred.cond == c]
                den = den.groupby("scene").n.sum()
                sc = den.index.values
                seed_res[ck] = dict(
                    precision=ratio_ci(num.reindex(sc).fillna(0).values, den.values, sc),
                    recall_label8=ratio_ci(ok[sel & g.in_label8.values].astype(float),
                                           np.ones(int((sel & g.in_label8.values).sum())), g.scene.values[sel & g.in_label8.values]),
                    recall_all=ratio_ci(ok[sel].astype(float), np.ones(int(sel.sum())), gs.scene.values))
            per_seed.append(seed_res)
        avg = {ck: {key: round(float(np.mean([s[ck][key][0] for s in per_seed])), 4) for key in per_seed[0][ck]}
               for ck in conds}
        sd = {ck: {key: round(float(np.std([s[ck][key][0] for s in per_seed])), 4) for key in per_seed[0][ck]}
              for ck in conds}
        out[m] = dict(seed_mean=avg, seed_std=sd, per_seed=per_seed)
        print(m, json.dumps(avg["all"]), flush=True)
    # 레이더 단독 동적 판정(|v_r| >= 0.5)의 조건별 균형 정확도 — analyze.py M6 의 '공통 ∩ 레이더 관측' 집합(5,406)을 조건별로 나눈 것
    D = g[g.t_idx >= 0]
    V = D[np.isfinite(D.vx) & np.isfinite(D.vy)]
    allm = np.ones(len(V), bool)
    for r in T.RUNS:
        allm &= V[f"{r}_ok"].values.astype(bool)
    RC = V[allm & (V.n_radar > 0).values]
    rd = {"n": int(len(RC))}
    for ck, c in conds.items():
        d = RC if c is None else RC[RC.cond == c]
        gm = np.hypot(d.vx, d.vy).values >= T.MOVE_TH
        res_c = {"n": int(len(d)), "n_moving": int(gm.sum())}
        preds_c = {"radar": np.abs(d.radar_vr.values) >= T.MOVE_TH, "teacher": (d.t_motion == "moving").values}
        for m in ["lang", "lidar_tok", "radar_tok"]:
            votes = np.stack([np.hypot(d[f"{m}_s{k}_vx"], d[f"{m}_s{k}_vy"]).values >= T.MOVE_TH for k in T.SEEDS]).sum(0)
            preds_c[m] = votes >= 2
        for k, pm in preds_c.items():
            rec = (pm & gm).sum() / max(gm.sum(), 1); spec = (~pm & ~gm).sum() / max((~gm).sum(), 1)
            res_c[k] = round(float((rec + spec) / 2), 4)
        rd[ck] = res_c
    out["radar_subset_dyn_bacc_by_cond"] = rd
    print("radar subset dyn bacc", json.dumps(rd))
    print("teacher", json.dumps({k: v[0] for k, v in out["teacher"]["all"].items()}))
    json.dump(out, open(os.path.join(T.OUT_DIR, "prec_recall.json"), "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
