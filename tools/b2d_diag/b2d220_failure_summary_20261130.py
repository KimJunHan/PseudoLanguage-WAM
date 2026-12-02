# 수정(2026-11-30): 새 파일 — 실패 경로 범주화·폴드 겹침·DS 손실 추정(CPU, per_route_*.json + stall_mechanism.json 사용).
import json, collections
OUT = "/home1/irteam/data-vol1/src/HiP-AD_refactor/results/b2d_220_failure_diag_20261130"
M = json.load(open(f"{OUT}/stall_mechanism.json"))
TWO = {"AccidentTwoWays", "ConstructionObstacleTwoWays", "ParkedObstacleTwoWays", "HazardAtSideLaneTwoWays"}
def cat(r, m):
    s = r["stalls"][0] if r.get("stalls") else {}
    if (m["f_go"] >= 0.9 and (r["n_collisions_layout"] > 0 or s.get("lat_dev", 0) > 3)) or (r["n_collisions_layout"] > 0 and s.get("lat_dev", 0) > 3):
        return "C5_offroute_stuck_barrier"
    if any(c == "collisions_vehicle" for c in s.get("coll_near", [])) and r["scen_type"] not in TWO:
        return "C4_vehicle_collision_then_stuck"
    if r["scen_type"] == "ControlLoss":
        return "C3_debris_false_obstacle_hardstop"
    if m["f_lowdv"] >= 0.5:
        return "C2_planner_waits_no_bypass"
    if m["f_zero"] >= 0.3 and r["scen_type"] in TWO:
        return "C1_twoway_bypass_headon_deadlock"
    if m["f_zero"] >= 0.3:
        return "C6_rescore_hardstop_other"
    return "C7_other"
summary = {}
comp_ds = {}
rows = {}
for tag in "AB":
    R = json.load(open(f"{OUT}/per_route_{tag}.json"))
    comp = [r["ds"] for r in R if r["status"] == "Completed"]
    comp_ds[tag] = sum(comp) / len(comp)
    for r in R:
        if r["status"] == "Completed":
            continue
        m = M[f"{tag}:{r['route']}"]
        c = cat(r, m)
        rows[f"{tag}:{r['route']}"] = dict(cat=c, scen=r["scen_type"], ds=r["ds"], rc=r["rc"], status=r["status"],
                                           f_zero=round(m["f_zero"], 2), f_lowdv=round(m["f_lowdv"], 2), f_go=round(m["f_go"], 2))
for tag in "AB":
    cnt = collections.defaultdict(lambda: [0, 0.0])
    for k, v in rows.items():
        if k.startswith(tag + ":"):
            cnt[v["cat"]][0] += 1
            cnt[v["cat"]][1] += (comp_ds[tag] - v["ds"]) / 220   # 완주 경로 평균 DS 로 바뀐다고 볼 때 상한 이득
    summary[tag] = {c: dict(n=n, ds_gain_upper=round(g, 2)) for c, (n, g) in sorted(cnt.items())}
    summary[tag]["_completed_mean_ds"] = round(comp_ds[tag], 2)
# 폴드 겹침(경로 기준)
ra = {k.split(":")[1]: v["cat"] for k, v in rows.items() if k.startswith("A:")}
rb = {k.split(":")[1]: v["cat"] for k, v in rows.items() if k.startswith("B:")}
both = sorted(set(ra) & set(rb), key=int)
summary["overlap"] = dict(n_fail_A=len(ra), n_fail_B=len(rb), n_both=len(both),
                          same_cat=sum(ra[k] == rb[k] for k in both), only_A=sorted(set(ra) - set(rb), key=int),
                          only_B=sorted(set(rb) - set(ra), key=int))
json.dump(dict(summary=summary, routes=rows), open(f"{OUT}/summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
