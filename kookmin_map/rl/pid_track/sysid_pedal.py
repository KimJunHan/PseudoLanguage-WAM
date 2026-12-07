# CARLA Lincoln MKZ 2020 페달 → 종가속도 맵 식별 (MPC·연속 브레이크 역변환용).
#   각 시험: 속도 P 제어로 v0 까지 실제 주행 가속(변속 상태가 실주행과 같게) → 페달 (th, br) 1.5 s 유지 → 0.3~1.5 s 구간 속도 기울기.
#   (sv 컨테이너) python3 rl/pid_track/sysid_pedal.py --host 172.18.0.1 --port 2200 --out rl/pid_track/pedal_map.json
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from track_env import DT, TrackEnv  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=2200)
ap.add_argument("--town", default="Town04")
ap.add_argument("--out", required=True)
a = ap.parse_args()

V0 = [3, 6, 9, 12, 15, 18, 22]
TH = [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]
BR = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
env = TrackEnv(host=a.host, port=a.port, town=a.town, seed=1)


def new_ep():
    env.reset("route", 90.0)


def room(need_m):                       # 남은 경로 길이 확인 → 부족하면 새 에피소드
    if env.ref.s[-1] - env.cur["s"] < need_m:
        new_ep()


def drive(th, br, T):
    vs = []
    for _ in range(int(T / DT)):
        st = env.base_action()[0]        # 횡방향은 B2D PID 조향 그대로
        o, _ = env.step(st, th, br)
        vs.append(o["v"])
    return np.array(vs)


new_ep()
rows = []
for v0 in V0:
    for th, br in [(t, 0.0) for t in TH] + [(0.0, b) for b in BR]:
        room(v0 * 14 + 60)
        for _ in range(int(25 / DT)):    # v0 까지 가속·안정(최대 25 s)
            v = env.cur["v"]
            e = v0 - v
            thr = float(np.clip(0.55 + 0.25 * e, 0, 1)) if e > -0.5 else 0.0
            brk = 0.2 if e < -1.0 else 0.0
            st = env.base_action()[0]
            env.step(st, thr, brk)
            if abs(e) < 0.3:
                break
        vs = drive(th, br, 1.5)
        t = np.arange(len(vs)) * DT
        m = (t >= 0.3) & (vs > 0.05)
        acc = float(np.polyfit(t[m], vs[m], 1)[0]) if m.sum() >= 5 else float((vs[-1] - vs[0]) / 1.5)
        rows.append(dict(v0=v0, v_start=round(float(vs[0]), 2), th=th, br=br, acc=round(acc, 3)))
        print(rows[-1], flush=True)
json.dump(dict(V0=V0, TH=TH, BR=BR, rows=rows), open(a.out, "w"), indent=1)
print("saved", a.out)
