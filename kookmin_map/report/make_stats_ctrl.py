"""발표·논문용 최신 수치 모음 → sonata/hdmap/paper/stats_ctrl.json (호스트 python3)
  1) 시험 보고서 결과(report/test_report/results): PID · final · dense 이어 학습(ft, ft2 시드 5) × 2D/CARLA 기본·dense
  2) WAM 궤적 추종 벤치마크(rl/pid_track/results/cmp_*): 216 에피소드 평균
  3) WAM(LaQ-AD) B2D 폐루프 제어기 교체(rl/wam_cl/runs/*_ctrl6): 평가기 checkpoint + 틱별 제어 기록(그림자 B2D PID 대비 제동)
  python3 report/make_stats_ctrl.py"""
import csv, glob, json, math, os, re

import numpy as np

R = os.path.dirname(os.path.abspath(__file__)); SV = os.path.join(R, "..")
OUT = os.path.join(SV, "sonata/hdmap/paper/stats_ctrl.json")
st = {}

# ------------------------------------------------------------------ 1) 시험 보고서
TR = os.path.join(R, "test_report/results")


def _sets(tag):
    d = os.path.join(TR, tag); out = {}
    for f in ("eval2d.json", "eval2d_pid.json"):
        if os.path.exists(f"{d}/{f}"):
            e = json.load(open(f"{d}/{f}"))
            for s in ("base", "dense"):
                E = e["sets"].get(s, {}).get("episodes")
                if E: out[s] = E
    for s in ("carla", "carla_dense"):
        rows = []
        for f in glob.glob(f"{d}/{s}/site*/*.csv") + glob.glob(f"{d}/{s}/*.csv"): rows += list(csv.DictReader(open(f)))
        if rows: out[s] = rows
    return {s: dict(n=len(E), sr=sum(int(x["success"]) for x in E) / len(E), coll=sum(int(x["collided"]) for x in E) / len(E)) for s, E in out.items()}


st["test"] = {t: _sets(t) for t in sorted(os.listdir(TR)) if os.path.isdir(os.path.join(TR, t))}

# ------------------------------------------------------------------ 2) 궤적 추종 벤치마크
PT = os.path.join(SV, "rl/pid_track/results")
KEYS = ["done", "cte_rms", "cte_max", "hdg_rms_deg", "v_err_rms", "v_over", "jerk_rms", "a_lat_max", "a_lon_min", "brake_toggles", "stop_err"]
trk = {}
for n in ("b2d", "pp_pid", "cascade", "res_v1_650k", "res_v1_1250k"):
    f = f"{PT}/cmp_{n}/episodes.json"
    if not os.path.exists(f): continue
    E = json.load(open(f)); m = {}
    for k in KEYS:
        v = [float(e[k]) for e in E if k in e and e[k] is not None and not (isinstance(e[k], float) and math.isnan(e[k]))]
        m[k] = float(np.mean(v)) if v else None
    m["n"] = len(E); m["fail"] = sum(1 for e in E if float(e.get("done", 0)) < 1)
    trk[n] = m
st["track"] = trk
vs = os.path.join(SV, "rl/pid_track/runs/res_v2/val/scores.json")
if os.path.exists(vs): st["res_v2_val"] = json.load(open(vs))

# ------------------------------------------------------------------ 3) WAM 폐루프
WR = os.path.join(SV, "rl/wam_cl/runs"); wam = {}
for n in ("b2d_pid_ctrl6", "cascade_ctrl6", "cascade_res_ctrl6", "cascade_safe_ctrl6", "cascade_safel_ctrl6", "cascade_safelh_ctrl6", "cascade_safel_lite_ctrl6", "cascade_safel_g2_ctrl6", "cascade_safel_g4_ctrl6", "cascade_safel_g10_ctrl6"):
    f = f"{WR}/{n}/ckpt.json"
    if not os.path.exists(f): continue
    d = json.load(open(f)); g = dict(zip(d.get("labels", []), d.get("values", [])))
    if "Avg. driving score" not in g: print("미완료 건너뜀", n); continue
    routes = []
    for r in d["_checkpoint"]["records"]:
        inf = {k: len(v) for k, v in r["infractions"].items() if v and k != "min_speed_infractions"}
        routes.append(dict(id=r["route_id"].split("_")[1], name=r["scenario_name"] if "scenario_name" in r else "", status=r["status"],
                           rc=r["scores"]["score_route"], ds=r["scores"]["score_composed"], inf=inf, t=r["meta"].get("duration_game")))
    ent = dict(ds=float(g["Avg. driving score"]), rc=float(g["Avg. route completion"]), pen=float(g["Avg. infraction penalty"]),
               coll_veh=sum(x["inf"].get("collisions_vehicle", 0) for x in routes), blocked=sum(x["inf"].get("vehicle_blocked", 0) for x in routes),
               off_lane=sum(x["inf"].get("outside_route_lanes", 0) for x in routes), routes=routes)
    # 틱별 제어 기록: 그림자 B2D PID(같은 계획으로 계산만 한 값) 대비 제동
    lags, brk_ratio, ms, mg = {}, [], [], []
    for c in sorted(glob.glob(f"{WR}/{n}/save/ctrl_*.npz")):
        L = np.load(c)["log"]; br, bbr, m_ = L[:, 4], L[:, 7], L[:, 10]
        rid = re.search(r"Scenario_(\d+)_", c).group(1)
        wb = bbr > 0; on = np.where(wb[1:] & ~wb[:-1])[0] + 1
        lag = [int(np.argmax(br[i:] > 0.05)) if (br[i:] > 0.05).any() else len(br) - i for i in on]
        lags[rid] = float(np.median(lag)) * 0.05 if lag else None
        brk_ratio.append(float(br[wb].mean()) if wb.any() else 0.0); ms += list(m_)
        if L.shape[1] > 11: mg += list(L[:, 11])
    if lags: ent.update(brake_lag_s=lags, brake_when_pid_brakes=float(np.mean(brk_ratio)), ctrl_ms=float(np.mean(ms)), ctrl_ms_p99=float(np.percentile(ms, 99)))
    if mg: mg = np.asarray(mg); ent.update(merge_frac_hard=float((mg == 2).mean()), merge_frac_soft=float((mg == 1).mean()), merge_frac_hold=float((mg == 3).mean()), merge_frac_launch=float((mg == 4).mean()))
    tc = f"{WR}/{n}/teacher_client.jsonl"
    if os.path.exists(tc):
        sec = [json.loads(l)["sec"] for l in open(tc) if l.strip().startswith("{")]
        ent["teacher_ms"] = 1000 * float(np.median(sec)) if sec else None
    wam[n] = ent
st["wam"] = wam
# 경로 이름(평가기 저장 폴더명에서)
for n, ent in wam.items():
    for r in ent["routes"]:
        m = glob.glob(f"{WR}/{n}/save/routes_ctrl6_RouteScenario_{r['id']}_rep0_*")
        if m: r["town"], r["name"] = re.search(r"rep0_(Town\w+?)_(\w+?)_\d+_\d+_\d\d_\d\d_", os.path.basename(m[0])).groups()

json.dump(st, open(OUT, "w"), indent=1, ensure_ascii=False, default=float)
print("saved", OUT)
for n, e in wam.items(): print(n, round(e["ds"], 1), e.get("brake_lag_s"), e.get("ctrl_ms"), e.get("teacher_ms"))
for n, m in trk.items(): print(n, {k: round(v, 3) for k, v in m.items() if isinstance(v, float)})
