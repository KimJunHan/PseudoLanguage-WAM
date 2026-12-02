# 수정(2026-11-30): 새 파일 — B2D 220 경로 폐쇄루프(GRPO full_s0 EMA, 교사 폴드 A·B) 실패(TickRuntime·blocked) 원인 진단. CPU 전용, 기록만 읽음.
#   입력: evaluation/<run>/<sub>/score_n*/merged.json, routes/n*/*.xml, save/<split>_<save_name>/{metas,metric_info.json}
#   출력: results/b2d_220_failure_diag_20261130/{per_route_<run>.csv, per_route_<run>.json, summary.json}
import csv
import glob
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import numpy as np

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
OUT = f"{ROOT}/results/b2d_220_failure_diag_20261130"
RUNS = {
    "A": f"{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_foldA/b2d220",
    "B": f"{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_foldB/b2d220",
    "dev10A": f"{ROOT}/evaluation/b2d_grpo_full_s0_dev10_foldA/dev10",
    "dev10B": f"{ROOT}/evaluation/b2d_grpo_full_s0_dev10_foldB/dev10",
}
DT = 0.1          # metas 는 2 틱(20 Hz)마다 → 0.1 s
STALL_V = 0.1     # ActorBlockedTest 와 같은 기준 m/s
CREEP_V = 2.0
CMD = {0: "LEFT", 1: "RIGHT", 2: "STRAIGHT", 3: "LANEFOLLOW", 4: "CHG_L", 5: "CHG_R"}
COORD = re.compile(r"x=(-?[\d.]+), y=(-?[\d.]+)")


def load_routes(base):
    routes = {}
    for f in glob.glob(f"{base}/routes/n*/*.xml"):
        for r in ET.parse(f).getroot().findall("route"):
            wps = np.array([[float(p.get("x")), float(p.get("y"))] for p in r.find("waypoints").findall("position")])
            scs = []
            for s in r.find("scenarios").findall("scenario"):
                tp = s.find("trigger_point")
                scs.append(dict(name=s.get("name"), type=s.get("type"),
                                xy=(float(tp.get("x")), float(tp.get("y")))))
            routes[r.get("id")] = dict(wps=wps, scen=scs, town=r.get("town"),
                                       split=os.path.basename(f)[:-4])
    return routes


def arclen(wps):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(wps, axis=0), axis=1))]
    return d


def project(wps, s, xy):
    i = int(np.argmin(np.linalg.norm(wps - np.asarray(xy), axis=1)))
    return float(s[i]), float(np.linalg.norm(wps[i] - np.asarray(xy)))


def runs_of(mask):
    out, st = [], None
    for i, m in enumerate(mask):
        if m and st is None:
            st = i
        if not m and st is not None:
            out.append((st, i)); st = None
    if st is not None:
        out.append((st, len(mask)))
    return out


def analyse_route(rec, rt, save_dir):
    wps = rt["wps"]; s = arclen(wps); L = s[-1]
    res = dict(route=rec["route_id"].split("_")[1], scen_type=rt["scen"][0]["type"] if rt["scen"] else "",
               town=rec["town_name"], status=rec["status"], ds=rec["scores"]["score_composed"],
               rc=rec["scores"]["score_route"], pen=rec["scores"]["score_penalty"],
               dur=rec["meta"]["duration_game"], route_len=rec["meta"]["route_length"])
    inf = rec["infractions"]
    for k in ("collisions_vehicle", "collisions_layout", "collisions_pedestrian", "red_light", "stop_infraction",
              "outside_route_lanes", "yield_emergency_vehicle_infractions", "scenario_timeouts", "route_dev"):
        res["n_" + k] = len(inf.get(k, []))
    if save_dir is None:
        res["save"] = None
        return res
    metas = sorted(glob.glob(f"{save_dir}/metas/*.json"), key=lambda p: int(os.path.basename(p)[:-5]))
    try:
        mi = json.load(open(f"{save_dir}/metric_info.json"))
    except Exception:
        mi = {}
    fr, v, dv, br, th, cmd, tgt, pt_end, ps_end = [], [], [], [], [], [], [], [], []
    for p in metas:
        m = json.load(open(p))
        fr.append(int(os.path.basename(p)[:-5])); v.append(m["speed"]); dv.append(m["desired_speed"])
        br.append(m["brake"]); th.append(m["throttle"]); cmd.append(m["command"])
        tgt.append(float(np.linalg.norm(m["target_point"])))
        pt_end.append(float(np.linalg.norm(m["plan_temp"][-1]))); ps_end.append(float(np.linalg.norm(m["plan_spat"][-1])))
    v = np.array(v); dv = np.array(dv); br = np.array(br); th = np.array(th); cmd = np.array(cmd)
    n = len(v)
    res["save"] = os.path.basename(save_dir); res["n_frames"] = n
    if n == 0:
        return res
    stall = v < STALL_V
    res["t_total"] = n * DT
    res["t_stall"] = float(stall.sum() * DT)
    res["t_creep"] = float(((v >= STALL_V) & (v < CREEP_V)).sum() * DT)
    res["v_mean"] = float(v.mean())
    res["v_mean_moving"] = float(v[~stall].mean()) if (~stall).any() else 0.0
    # 출발 직후(처음 2 s) 정지는 제외하지 않는다 — 시작 지연도 원인
    rr = runs_of(stall)
    rr = sorted(rr, key=lambda a: a[1] - a[0], reverse=True)
    stalls = []
    for (a, b) in rr[:3]:
        if (b - a) * DT < 5:
            continue
        loc = mi.get(str(fr[a]), {}).get("location")
        prog, lat = project(wps, s, loc[:2]) if loc else (float("nan"), float("nan"))
        seg = slice(a, b)
        d = dict(t0=a * DT, dur=(b - a) * DT, ends_route=(b == n), prog_m=prog, prog_frac=prog / L if L else float("nan"),
                 lat_dev=lat, loc=loc[:2] if loc else None,
                 frac_dv_lt04=float((dv[seg] < 0.4).mean()), dv_med=float(np.median(dv[seg])),
                 dv_p90=float(np.percentile(dv[seg], 90)),
                 frac_brake=float((br[seg] > 0).mean()), thr_mean=float(th[seg].mean()),
                 cmd=Counter(CMD.get(int(c), str(c)) for c in cmd[seg]).most_common(1)[0][0],
                 plan_temp_end_med=float(np.median(np.array(pt_end)[seg])),
                 plan_spat_end_med=float(np.median(np.array(ps_end)[seg])),
                 tgt_dist_med=float(np.median(np.array(tgt)[seg])))
        # 가장 가까운 시나리오 트리거(경로 호 길이 기준)
        best = None
        for sc in rt["scen"]:
            sp, _ = project(wps, s, sc["xy"])
            dd = prog - sp
            if best is None or abs(dd) < abs(best[1]):
                best = (sc["type"], dd)
        if best:
            d["near_scen"], d["after_trigger_m"] = best[0], float(best[1])
        # 정지 위치 근처(15 m) 충돌 기록
        near = []
        for k in ("collisions_vehicle", "collisions_layout", "collisions_pedestrian"):
            for txt in inf.get(k, []):
                mm = COORD.search(txt)
                if mm and loc and math.hypot(float(mm.group(1)) - loc[0], float(mm.group(2)) - loc[1]) < 15:
                    near.append(k)
        d["coll_near"] = near
        stalls.append(d)
    res["stalls"] = stalls
    # 정지 아닌 '느린 주행' 지표: 움직이는 동안 desired_speed 중앙값
    res["dv_med_moving"] = float(np.median(dv[~stall])) if (~stall).any() else 0.0
    res["frac_dv_lt04_all"] = float((dv < 0.4).mean())
    return res


def classify(r):
    """정지·저속 원인 범주(기록 기반 1차 분류)."""
    if r.get("save") is None or not r.get("n_frames"):
        return "no_record"
    st = r["stalls"]
    if not st:
        return "creep_no_long_stall"
    m = st[0]
    if m["coll_near"]:
        return "stall_after_collision"
    if m["frac_dv_lt04"] >= 0.8:
        return "planner_stop"            # 계획 속도 < 0.4 → PID 제동(모델이 멈춤을 고름)
    if m["frac_dv_lt04"] <= 0.2 and m["thr_mean"] > 0.2:
        return "throttle_but_no_motion"   # 계획은 가자는데 차가 안 움직임(물리적 걸림·접촉)
    return "planner_stop_go_oscillation"


def main():
    os.makedirs(OUT, exist_ok=True)
    allres = {}
    for tag, base in RUNS.items():
        mj = sorted(glob.glob(f"{base}/score_n*/merged.json"))
        if not mj:
            print("no merged", tag); continue
        recs = json.load(open(mj[0]))["_checkpoint"]["records"]
        routes = load_routes(base)
        out = []
        for rec in recs:
            rid = rec["route_id"].split("_")[1]
            rt = routes[rid]
            cands = glob.glob(f"{base}/save/*_{rec['save_name']}")
            sd = cands[0] if len(cands) == 1 else None
            r = analyse_route(rec, rt, sd)
            r["cat"] = classify(r) if rec["status"] != "Completed" else ""
            out.append(r)
        allres[tag] = out
        json.dump(out, open(f"{OUT}/per_route_{tag}.json", "w"), indent=1)
        cols = ["route", "scen_type", "town", "status", "ds", "rc", "pen", "dur", "route_len", "t_stall", "t_creep",
                "v_mean", "v_mean_moving", "dv_med_moving", "cat", "n_collisions_vehicle", "n_collisions_layout",
                "n_outside_route_lanes", "n_red_light", "n_stop_infraction"]
        scols = ["t0", "dur", "ends_route", "prog_frac", "lat_dev", "frac_dv_lt04", "dv_med", "frac_brake", "thr_mean",
                 "cmd", "near_scen", "after_trigger_m", "plan_temp_end_med", "coll_near"]
        with open(f"{OUT}/per_route_{tag}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols + ["s1_" + c for c in scols])
            for r in out:
                s1 = r.get("stalls", [{}])
                s1 = s1[0] if s1 else {}
                w.writerow([r.get(c, "") for c in cols] + [s1.get(c, "") for c in scols])
        print(tag, len(out), Counter(r["cat"] for r in out if r["cat"]))
    json.dump({k: len(v) for k, v in allres.items()}, open(f"{OUT}/summary_counts.json", "w"))


if __name__ == "__main__":
    main()
