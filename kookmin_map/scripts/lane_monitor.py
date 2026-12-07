"""ego 차선 중심 이탈 측정 (CARLA 지도 기준). 회전 반경·차선 침범 진단용.

  python scripts/lane_monitor.py --sec 120
출력: 직선/교차로(junction) 구간별 |횡방향 오프셋| 중앙값·p95·최대, 0.9 m 이상 이탈 비율, 충돌 수
"""
import argparse
import math
import os
import time

import carla
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=120.0, help="측정 시간 (벽시계 초)")
    a = ap.parse_args()
    cl = carla.Client(os.environ.get("CARLA_HOST", "localhost"), int(os.environ.get("CARLA_PORT", 2000)))
    cl.set_timeout(10)
    w = cl.get_world()
    m = w.get_map()
    w.wait_for_tick(10.0)          # sync 모드: 새 클라이언트는 첫 tick 전까지 actor 가 안 보임
    ego = next(v for v in w.get_actors().filter("vehicle.*") if v.attributes.get("role_name") == "ego_vehicle")
    col = w.spawn_actor(w.get_blueprint_library().find("sensor.other.collision"), carla.Transform(), attach_to=ego)
    hits = []
    col.listen(lambda e: hits.append(e.other_actor.type_id))
    rec = {"straight": [], "junction": []}
    t0, last = time.time(), None
    try:
        while time.time() - t0 < a.sec:
            snap = w.wait_for_tick(5.0)
            if last is not None and snap.timestamp.elapsed_seconds - last < 0.1:
                continue
            last = snap.timestamp.elapsed_seconds
            tf = ego.get_transform()
            v = ego.get_velocity()
            if math.hypot(v.x, v.y) < 1.0:
                continue
            wp = m.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
            f = wp.transform.get_forward_vector()
            d = tf.location - wp.transform.location
            lat = abs(-f.y * d.x + f.x * d.y)
            rec["junction" if wp.is_junction else "straight"].append(lat)
    finally:
        col.stop()   # destroy 는 sync 모드에서 CARLA 서버 정지를 유발한 적이 있어 listen 만 멈춘다
    for k, x in rec.items():
        x = np.array(x)
        if len(x):
            print(f"{k:9s} n={len(x):4d} |lat| med={np.median(x):.2f} p95={np.percentile(x, 95):.2f} "
                  f"max={x.max():.2f} m, >0.9 m: {100 * (x > 0.9).mean():.0f}%")
    print("collisions:", len(set(hits)), sorted(set(hits))[:5])


if __name__ == "__main__":
    main()
