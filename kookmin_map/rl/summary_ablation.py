"""PPO 기여 모듈 ablation 요약 (rl/runs_v6/ppo*_s*/eval.json).
변형별: 평균 성공률, 충돌률, 위험 cost(TTC<1.5 s 스텝 + 충돌 5), 개입률(gate), 주요 시나리오 성공률, PPO 대비 Welch t-검정(성공률·충돌률).
  python3 rl/summary_ablation.py [runs_v6]"""
import glob, json, os, sys
import numpy as np
from scipy import stats
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1] if len(sys.argv) > 1 else "runs_v6")
D = {}
for f in sorted(glob.glob(os.path.join(R, "ppo*_s*/eval.json"))):
    D.setdefault(os.path.basename(os.path.dirname(f)).rsplit("_s", 1)[0], []).append(json.load(open(f)))
names = sorted(D, key=lambda n: (n.count("+"), n))
FOCUS = ["ped_occluded", "bike_occluded", "ped_dart", "construction", "construction_closure", "parked_clear"]
short = {"ped_occluded": "pedOcc", "bike_occluded": "bikeOcc", "ped_dart": "dart", "construction": "constr", "construction_closure": "closure", "parked_clear": "parkClr"}
print(f"{'variant':26s}{'n':>3s}{'SR':>12s}{'coll':>10s}{'cost':>8s}{'gate':>6s}" + "".join(f"{short[k]:>9s}" for k in FOCUS) + "   p(SR)  p(coll)")
base = D.get("ppo")
for n in names:
    rs = D[n]; sr = [r["_all"]["sr"] for r in rs]; co = [r["_all"]["coll"] for r in rs]
    cost = [r["_all"].get("cost", np.nan) for r in rs]; gate = [r["_all"].get("gate_on", np.nan) for r in rs]
    row = f"{n:26s}{len(rs):3d}{np.mean(sr) * 100:7.1f}±{np.std(sr) * 100:3.1f}{np.mean(co) * 100:6.1f}±{np.std(co) * 100:3.1f}{np.nanmean(cost):8.2f}{np.nanmean(gate):6.2f}"
    row += "".join(f"{np.mean([r[k]['sr'] for r in rs]) * 100:9.0f}" for k in FOCUS)
    if base and n != "ppo" and len(rs) > 1:
        p1 = stats.ttest_ind(sr, [r["_all"]["sr"] for r in base], equal_var=False).pvalue
        p2 = stats.ttest_ind(co, [r["_all"]["coll"] for r in base], equal_var=False).pvalue
        row += f"   {p1:5.3f}  {p2:5.3f}"
    print(row)
