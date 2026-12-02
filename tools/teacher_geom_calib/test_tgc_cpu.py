# 신규(2026-12-01): CPU 시험 — 자차 운동 보정·연결·궤적 속도·지표가 합성 자료에서 정답을 내는지.
#   사용: PYTHONPATH=. python tools/teacher_geom_calib/test_tgc_cpu.py
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tgc_common as G  # noqa: E402
import tracks as TR  # noqa: E402


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def synth(noise=0.0, seed=0):
    """자차: 반시계 원운동(속력 8 m/s, 각속도 0.2 rad/s). 물체 2 개: 전역 등속 (3, −1), (0, 0) m/s."""
    rng = np.random.default_rng(seed)
    F, S = [], []
    obj0 = [np.array([20.0, 5.0]), np.array([10.0, -8.0])]; ov = [np.array([3.0, -1.0]), np.zeros(2)]
    for k in range(6):
        tsec = 0.5 * k; yaw = 0.3 + 0.2 * tsec
        ego = np.array([100.0, 50.0]) + 40 * np.array([math.sin(0.2 * tsec), 1 - math.cos(0.2 * tsec)])
        R = rotz(yaw); t = np.array([ego[0], ego[1], 1.0])
        tok = f"t{k}"
        F.append(dict(token=tok, scene="s", k=k, ts=int(tsec * 1e6), R=R, t=t))
        for i in range(2):
            pg = obj0[i] + ov[i] * tsec
            pl = R.T @ (np.array([pg[0], pg[1], 0.0]) - t)
            pl[:2] += noise * rng.standard_normal(2)
            vl = R.T @ np.array([ov[i][0], ov[i][1], 0.0])
            S.append(dict(token=tok, slot=i, name="car" if i == 0 else "barrier", x=pl[0], y=pl[1], tvx=vl[0], tvy=vl[1],
                          ts=int(tsec * 1e6), gvx=vl[0], gvy=vl[1]))
    return pd.DataFrame(S), pd.DataFrame(F)


def test_exact():
    S, F = synth()
    for pred in ("txt", "0"):
        prev, cost = TR.link(S, F, 2.5 if pred == "txt" else 3.5, pred)
        assert (prev[S.ts.to_numpy() > 0] >= 0).all(), (pred, prev)
        for causal in (True, False):
            o = TR.track_fit(S, F, prev, 3, causal)
            err = np.hypot(o["vx"] - S.gvx, o["vy"] - S.gvy)[S.ts.to_numpy() > 0]
            assert err.max() < 1e-6, (pred, causal, err.max())
            assert np.hypot(o["sx"] - S.x, o["sy"] - S.y).max() < 1e-6
    print("정확 합성: 연결·궤적 속도·평활 위치 오차 < 1e-6 통과")


def test_noise_reduces():
    S, F = synth(noise=0.3, seed=1)
    prev, _ = TR.link(S, F, 3.5, "txt")
    o1 = TR.track_fit(S, F, prev, 1, True); o3 = TR.track_fit(S, F, prev, 3, False)
    e1 = np.nanmean(np.hypot(o1["vx"] - S.gvx, o1["vy"] - S.gvy)); e3 = np.nanmean(np.hypot(o3["vx"] - S.gvx, o3["vy"] - S.gvy))
    assert e3 < e1, (e1, e3)
    print(f"잡음 0.3 m: W1 인과 {e1:.3f} > W3 양방향 {e3:.3f} m/s 통과")


def test_metrics():
    y = np.array([1, 0, 1, 0, 0]); p = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert abs(G.average_precision(p, y) - (1 + 2 / 3) / 2) < 1e-9
    m = G.vel_metrics([1, 0, 0], [0, 0, 0], [1, 0, 2], [0, 0, 0], ["car", "car", "barrier"])
    assert m["n_ave"] == 2 and abs(m["AVE"]) < 1e-9 and m["n"] == 3
    assert G.scene_fold("73030fb67d3c46cfb5e590168088ae39") in (0, 1)
    print("지표 통과")


if __name__ == "__main__":
    test_exact(); test_noise_reduces(); test_metrics()
    print("ALL OK")
