"""ego 의 신호 준수를 CARLA GT 로 측정 (읽기 전용 — Autoware 연동 sync mode 중에도 안전: tick·destroy 안 함).

ego 차로 앞의 신호(정지선 = traffic light stop waypoint 중 ego 와 같은 road/lane)를 찾아 매 tick 기록하고,
접근 사례별로 판정한다:
  red_run    : 적색(또는 황색 진입 후 적색)인데 정지선을 넘음
  red_stop   : 적색에 정지선 앞에서 정지 (정상)
  green_stop : 녹색인데 정지선 25 m 안에서 2 s(sim) 이상 정지 (잘못된 정지)
  green_go   : 녹색에 정지 없이 통과 (정상)
  late_go    : 적→녹 전환 후 출발까지 3 s(sim) 이상 걸림

    python scripts/tl_monitor.py --sec 300
"""
import argparse
import math
import os
import time

import carla


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 2000)))
    ap.add_argument("--sec", type=float, default=300.0, help="벽시계 측정 시간")
    a = ap.parse_args()
    c = carla.Client(a.host, a.port)
    c.set_timeout(20.0)
    w = c.get_world()
    w.wait_for_tick(10.0)
    m = w.get_map()
    ego = next(v for v in w.get_actors().filter("vehicle.*") if v.attributes.get("role_name") == "ego_vehicle")
    lights = list(w.get_actors().filter("traffic.traffic_light"))
    stops = []                                   # (light, stop waypoint)
    for tl in lights:
        for wp in tl.get_stop_waypoints():
            stops.append((tl, wp))
    print(f"lights {len(lights)}, stop lines {len(stops)}", flush=True)

    events, cur = [], None                       # cur: 현재 접근 중인 정지선 상태
    t_end = time.time() + a.sec
    while time.time() < t_end:
        snap = w.wait_for_tick(10.0)
        ts = snap.timestamp.elapsed_seconds
        try:
            tf = ego.get_transform()
        except RuntimeError:
            continue
        v = ego.get_velocity()
        spd = math.hypot(v.x, v.y)
        ewp = m.get_waypoint(tf.location)
        fwd = tf.get_forward_vector()
        best = None
        for tl, wp in stops:
            if wp.road_id != ewp.road_id or wp.lane_id != ewp.lane_id:
                continue
            d = (wp.transform.location.x - tf.location.x) * fwd.x + (wp.transform.location.y - tf.location.y) * fwd.y
            if -3.0 < d < 45.0 and (best is None or d < best[1]):
                best = (tl, d)
        if best is None:
            if cur is not None and cur["d"] < 5.0:   # 정지선을 지나 다른 도로로 넘어감
                finish(cur, events, crossed=True)
            elif cur is not None:
                finish(cur, events, crossed=False)
            cur = None
            continue
        tl, d = best
        st = str(tl.state)
        if cur is None or cur["id"] != tl.id:
            if cur is not None:
                finish(cur, events, crossed=cur["d"] < 5.0)
            cur = dict(id=tl.id, d=d, t0=ts, stop_red=False, green_stop_t=0.0, cross_state=None,
                       t_green=None, t_go=None, last_t=ts, states=set(), min_d=d)
        dt = ts - cur["last_t"]
        cur["last_t"] = ts
        cur["states"].add(st)
        if d < 0 <= cur["d"] and cur["cross_state"] is None:
            cur["cross_state"] = st
        cur["d"], cur["min_d"] = d, min(cur["min_d"], d)
        if spd < 0.3 and 0 < d < 25:
            if "Red" in st or "Yellow" in st:
                cur["stop_red"] = True
            elif "Green" in st:
                cur["green_stop_t"] += dt
        if "Green" in st and cur["stop_red"] and cur["t_green"] is None:
            cur["t_green"] = ts
        if cur["t_green"] is not None and cur["t_go"] is None and spd > 1.0:
            cur["t_go"] = ts
    if cur is not None:
        finish(cur, events, crossed=cur["d"] < 0)
    from collections import Counter
    cnt = Counter(e["kind"] for e in events)
    print("== summary:", dict(cnt), flush=True)


def finish(cur, events, crossed):
    kinds = []
    cs = cur["cross_state"] or ""
    if crossed and "Red" in cs:
        kinds.append("red_run")
    elif cur["stop_red"]:
        kinds.append("red_stop")
    if cur["green_stop_t"] > 2.0:
        kinds.append("green_stop")
    elif crossed and "Green" in cs and not cur["stop_red"]:
        kinds.append("green_go")
    if cur["t_green"] is not None and (cur["t_go"] is None or cur["t_go"] - cur["t_green"] > 3.0):
        kinds.append("late_go")
    for k in kinds or ["other"]:
        e = dict(kind=k, tl=cur["id"], cross=cs, states=sorted(cur["states"]),
                 green_stop=round(cur["green_stop_t"], 1),
                 go_delay=None if cur["t_green"] is None or cur["t_go"] is None else round(cur["t_go"] - cur["t_green"], 1))
        events.append(e)
        print(e, flush=True)


if __name__ == "__main__":
    main()
