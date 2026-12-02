# 신규(2026-12-01): 재현 확인(사전 등록 §0) — 새 칸 표가 기존 M1·M4 val 수치와 같은지. 원본 교사만, 선택에 쓰지 않음.
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tgc_common as G  # noqa: E402

S = pd.read_pickle(G.SLOTS)  # 자체 생성 표(build_slots.py 출력)
V = S[S.split == "val"]
old = pd.read_pickle(os.path.join(G.ROOT, "results/teacher_geometry_sensors_20261201/teacher_table.pkl"))  # 기존 자체 산출물
gt = pd.read_pickle(os.path.join(G.ROOT, "results/teacher_geometry_sensors_20261201/gt_table.pkl"))
out = dict(n_slots=len(V), m2=int(V.m2.sum()), precision2=float(V.m2.mean()), m4=int(V.m4.sum()))
j = V.merge(old[["token", "slot", "matched2", "matched4"]], on=["token", "slot"], how="outer", indicator=True)
out["slot_join_both"] = int((j._merge == "both").sum()); out["m2_disagree"] = int((j.m2 != j.matched2).sum()); out["m4_disagree"] = int((j.m4 != j.matched4).sum())
E = V[V.m2 & np.isfinite(V.g2vx)]
out["vel_own"] = G.vel_metrics(E.tvx.fillna(np.nan), E.tvy, E.g2vx, E.g2vy, E.name)
# 공통 집합(기존 gt_table 의 12 모델 실행 모두 짝)
ok = np.ones(len(gt), bool)
for c in [c for c in gt.columns if c.endswith("_ok") and c != "fut_ok"]:  # 모델 실행 짝 열만
    ok &= gt[c].to_numpy(bool)
C = gt[ok & (gt.t_idx >= 0) & np.isfinite(gt.vx) & np.isfinite(gt.vy)][["token", "t_idx"]].rename(columns=dict(t_idx="slot"))
EC = E.merge(C, on=["token", "slot"])
out["vel_common"] = G.vel_metrics(EC.tvx, EC.tvy, EC.g2vx, EC.g2vy, EC.name, text_moving=(EC.motion == "moving").to_numpy())
out["ref"] = dict(precision2=0.2934199191571135, m2=13284, m4=21282, own_AVE=1.4736521848182704, own_n_ave=10685, own_mAVE=1.2286218621031635,
                  common_AVE=1.5470433158379595, common_n_ave=9130, common_bacc=0.8575259743128072)
json.dump(out, open(os.path.join(G.OUT, "repro_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
