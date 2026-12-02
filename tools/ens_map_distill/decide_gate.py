# 수정(2026-11-30): 새 파일 — 앙상블 지도 증류 관문 판정(사전 등록 docs/nusc_gpu2_direction_20261130.md §0.4 그대로).
#   입력: 갈래 B(기준)·E(처리) × 시드 0·1 의 train 부분집합(장면 4 번째마다 175 장면, 7,034 표본) summary.json.
#   Δ = 평균(E) − 평균(B). 잡음폭 δ(지표별) = max(|B_s0 − B_s1|, |E_s0 − E_s1|).
#   통과 = G1 Δ지도 ≥ +0.003 ∧ G2 Δ지도 > δ_지도 ∧ G3 시드마다 지도(E_s) > 지도(B_s)
#          ∧ G4 보호 지표(검출 mAP·NDS·AMOTA 재연결 후·전)가 좋은 쪽 기준 Δ ≥ −δ ∧ G5 계획 L2 avg Δ ≤ +0.005 m ∧ 충돌 avg Δ ≤ δ_충돌.
import json
import sys

R = "results/"
RUN = {"B": "ensmap_gate_arm_base", "E": "ensmap_gate_arm_ens"}
P = {(a, s): f"{R}{RUN[a]}_s{s}/eval_trainsub_ema6000/summary.json" for a in "BE" for s in (0, 1)}
S = {k: json.load(open(v)) for k, v in P.items()}
for k in ("split", "scene_stride", "n", "tracking_threshold", "tracking_relink"):
    vals = {S[x][k] for x in S}
    if len(vals) != 1:
        sys.exit(f"[판정 불가] {k} 가 갈래·시드마다 다르다: {vals}")
HIGH = ["map_mAP", "ped_crossing", "divider", "boundary", "det_mAP", "NDS", "AMOTA", "AMOTA_raw"]
LOW = ["L2_avg", "col_avg", "AMOTP"]
out = {"inputs": {f"{a}_s{s}": v for (a, s), v in P.items()}, "metrics": {}}   # 수정(2026-12-01): 튜플 키는 JSON 저장 불가(06:01 판정 실패 원인) → "B_s0" 형 문자열 키
for m in HIGH + LOW:
    b = [S[("B", s)][m] for s in (0, 1)]; e = [S[("E", s)][m] for s in (0, 1)]
    d = sum(e) / 2 - sum(b) / 2
    delta = max(abs(b[0] - b[1]), abs(e[0] - e[1]))
    good = d if m in HIGH else -d
    out["metrics"][m] = dict(B=b, E=e, delta_mean=d, noise=delta, good_side=good, paired=[e[i] - b[i] for i in (0, 1)])
M = out["metrics"]
g = {}
g["G1_dmap_ge_0.003"] = M["map_mAP"]["delta_mean"] >= 0.003
g["G2_dmap_gt_noise"] = M["map_mAP"]["delta_mean"] > M["map_mAP"]["noise"]
g["G3_each_seed_map_up"] = all(x > 0 for x in M["map_mAP"]["paired"])
g["G4_protect"] = {m: M[m]["good_side"] >= -M[m]["noise"] for m in ("det_mAP", "NDS", "AMOTA", "AMOTA_raw")}
g["G5_L2"] = M["L2_avg"]["delta_mean"] <= 0.005
g["G5_col"] = M["col_avg"]["delta_mean"] <= M["col_avg"]["noise"]
passed = g["G1_dmap_ge_0.003"] and g["G2_dmap_gt_noise"] and g["G3_each_seed_map_up"] and all(g["G4_protect"].values()) and g["G5_L2"] and g["G5_col"]
out["gates"] = g
out["verdict"] = "PASS" if passed else "FAIL"
json.dump(out, open(R + "nusc_gpu2_direction_20261130/verdict.json", "w"), indent=1, ensure_ascii=False)
for m in HIGH + LOW:
    x = M[m]
    print(f"{m:13s} B {x['B'][0]:.4f}/{x['B'][1]:.4f}  E {x['E'][0]:.4f}/{x['E'][1]:.4f}  Δ {x['delta_mean']:+.4f}  δ {x['noise']:.4f}")
print(json.dumps(g, ensure_ascii=False))
print("판정:", out["verdict"])
