"""6대 카메라가 모두 검출에 쓰이는지 확인: HiP-AD 검출(/hipad/detected_objects, base_link)을 CARLA GT 와 방향(섹터)별로 비교.

각 카메라 시야 방향(앞·앞좌·앞우·뒤·뒤좌·뒤우, 60° 섹터)에 있는 GT 차량·보행자(30 m 이내)가 검출되는 비율(recall)을 센다.
어떤 섹터만 recall 이 0 에 가까우면 그 카메라 영상·보정(calib)이 검출에 기여하지 못하는 것이다.
CARLA 는 읽기 전용(tick·destroy 안 함). Autoware 연동 drive 모드 실행 중에 사용.

    python scripts/cam_check.py --sec 120
"""
import argparse
import math
import os
import threading
import time

import numpy as np
import rclpy
from autoware_perception_msgs.msg import DetectedObjects
from rclpy.node import Node

import carla

SECTORS = [("FRONT", 0), ("FRONT_LEFT", 55), ("BACK_LEFT", 110), ("BACK", 180), ("BACK_RIGHT", -110),
           ("FRONT_RIGHT", -55)]          # B2D 카메라 yaw (base_link: + = 왼쪽)
WB = 2.85


def sector(az):
    return min(SECTORS, key=lambda s: abs((az - s[1] + 180) % 360 - 180))[0]


class Sub(Node):
    def __init__(self):
        super().__init__("cam_check")
        self.last = None
        self.create_subscription(DetectedObjects, "/hipad/detected_objects", self.cb, 1)

    def cb(self, m):
        self.last = np.array([[o.kinematics.pose_with_covariance.pose.position.x,
                               o.kinematics.pose_with_covariance.pose.position.y] for o in m.objects]).reshape(-1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=120.0)
    ap.add_argument("--range", type=float, default=30.0)
    a = ap.parse_args()
    rclpy.init()
    sub = Sub()
    threading.Thread(target=rclpy.spin, args=(sub,), daemon=True).start()
    c = carla.Client(os.environ.get("CARLA_HOST", "localhost"), int(os.environ.get("CARLA_PORT", 2000)))
    c.set_timeout(20.0)
    w = c.get_world()
    w.wait_for_tick(10.0)
    ego = next(v for v in w.get_actors().filter("vehicle.*") if v.attributes.get("role_name") == "ego_vehicle")
    hit = {s: 0 for s, _ in SECTORS}
    tot = {s: 0 for s, _ in SECTORS}
    t_end = time.time() + a.sec
    n = 0
    while time.time() < t_end:
        w.wait_for_tick(10.0)
        time.sleep(0.4)                                  # 검출 주기(벽시계 ~0.4 s)에 맞춰 표본 추출
        det = sub.last
        if det is None:
            continue
        T = np.array(ego.get_transform().get_inverse_matrix())
        n += 1
        for act in list(w.get_actors().filter("vehicle.*")) + list(w.get_actors().filter("walker.pedestrian.*")):
            if act.id == ego.id:
                continue
            l = act.get_location()
            p = T @ np.array([l.x, l.y, l.z, 1.0])         # CARLA 차량 좌표 (x 전방, y 오른쪽)
            x, y = p[0] + WB / 2, -p[1]                    # base_link (후륜축, y 왼쪽)
            r = math.hypot(p[0], p[1])
            if r > a.range or r < 2.0:
                continue
            s = sector(math.degrees(math.atan2(-p[1], p[0])))
            tot[s] += 1
            if len(det) and np.hypot(det[:, 0] - x, det[:, 1] - y).min() < 2.5:
                hit[s] += 1
    print(f"samples {n}, GT within {a.range:.0f} m")
    for s, _ in SECTORS:
        print(f"  {s:12s} GT {tot[s]:5d}  detected {hit[s]:5d}  recall {hit[s] / max(tot[s], 1):.2f}")
    rclpy.shutdown()


if __name__ == "__main__":
    main()
