"""보행자 검출률을 나이(adult/teenager/child)별로 CARLA GT 와 비교.

HiP-AD 검출(/hipad/detected_objects, base_link) 중 GT 보행자 위치 2 m 안의 검출을 매칭하고,
나이·거리 구간별 recall 과 매칭 검출의 점수(existence_probability) 분포를 출력한다.
점수 임계값 아래 검출까지 보려면 노드를 score_threshold 를 낮춰 실행한다.
CARLA 는 읽기 전용(tick·destroy 안 함). Autoware 연동 drive 모드 실행 중에 사용.

    python scripts/vru_check.py --sec 180
"""
import argparse
import math
import os
import threading
import time
from collections import defaultdict

import numpy as np
import rclpy
from autoware_perception_msgs.msg import DetectedObjects
from rclpy.node import Node

import carla

WB = 2.85
BINS = [(2, 10), (10, 20), (20, 30)]


class Sub(Node):
    def __init__(self):
        super().__init__("vru_check")
        self.last = None
        self.create_subscription(DetectedObjects, "/hipad/detected_objects", self.cb, 1)

    def cb(self, m):
        self.last = [(o.kinematics.pose_with_covariance.pose.position.x,
                      o.kinematics.pose_with_covariance.pose.position.y,
                      o.existence_probability,
                      o.classification[0].label if o.classification else -1) for o in m.objects]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=180.0)
    a = ap.parse_args()
    rclpy.init()
    sub = Sub()
    threading.Thread(target=rclpy.spin, args=(sub,), daemon=True).start()
    c = carla.Client(os.environ.get("CARLA_HOST", "localhost"), int(os.environ.get("CARLA_PORT", 2000)))
    c.set_timeout(20.0)
    w = c.get_world()
    w.wait_for_tick(10.0)
    ego = next(v for v in w.get_actors().filter("vehicle.*") if v.attributes.get("role_name") == "ego_vehicle")
    tot, hit = defaultdict(int), defaultdict(int)
    scores, labels = defaultdict(list), defaultdict(lambda: defaultdict(int))
    t_end = time.time() + a.sec
    while time.time() < t_end:
        w.wait_for_tick(10.0)
        time.sleep(0.4)
        det = sub.last
        if det is None:
            continue
        D = np.array([d[:2] for d in det]).reshape(-1, 2)
        T = np.array(ego.get_transform().get_inverse_matrix())
        for act in w.get_actors().filter("walker.pedestrian.*"):
            age = act.attributes.get("age", "?")
            l = act.get_location()
            p = T @ np.array([l.x, l.y, l.z, 1.0])
            r = math.hypot(p[0], p[1])
            b = next((b for b in BINS if b[0] <= r < b[1]), None)
            if b is None:
                continue
            x, y = p[0] + WB / 2, -p[1]
            tot[(age, b)] += 1
            if len(D):
                d = np.hypot(D[:, 0] - x, D[:, 1] - y)
                i = int(d.argmin())
                if d[i] < 2.0:
                    hit[(age, b)] += 1
                    scores[age].append(det[i][2])
                    labels[age][det[i][3]] += 1
    for age in sorted({k[0] for k in tot}):
        row = "  ".join(f"{b[0]}-{b[1]}m {hit[(age, b)]}/{tot[(age, b)]}={hit[(age, b)] / max(tot[(age, b)], 1):.2f}"
                        for b in BINS)
        s = np.array(scores[age])
        sc = f"score med {np.median(s):.2f} min {s.min():.2f}" if len(s) else "no match"
        print(f"{age:9s} {row}  | {sc}  labels {dict(labels[age])}", flush=True)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
