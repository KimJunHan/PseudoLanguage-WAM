# 수정(2026-12-03): 교사 v4 — 새 파일. GT 쪽 기하 도우미(CPU). 기존 v2/v3 코드는 import 만(무수정).
"""- surface_range(box): 라이다 원점에서 상자 BEV 바닥 사각형까지 최소 거리(원점이 안이면 0) = '가장 가까운 면' 거리.
- lidar2global / global2lidar: infos 의 lidar2ego·ego2global 로 4x4 변환.
- past_index(infos): 같은 장면 키프레임을 시각순으로 묶어 {token: [t-0.5, t-1.0, t-1.5 info 또는 None]}.
- track_disp(cur, past, j): 현재 상자 j 와 같은 instance 의 과거 중심을 현재 라이다 좌표로 옮긴 뒤 (현재 − 과거) BEV 변위."""
import collections
import math

import numpy as np
from pyquaternion import Quaternion


def surface_range(b):
    x, y, _, l, w, _, yaw = [float(v) for v in b[:7]]
    c, s = math.cos(yaw), math.sin(yaw)
    # 원점(0,0)을 상자 좌표로: u = (0-x)c + (0-y)s, v = -(0-x)s + (0-y)c
    u = -x * c - y * s; v = x * s - y * c
    du = max(abs(u) - l / 2, 0.0); dv = max(abs(v) - w / 2, 0.0)
    return math.hypot(du, dv)


def _T(t, q):
    M = np.eye(4); M[:3, :3] = Quaternion(q).rotation_matrix; M[:3, 3] = t
    return M


def lidar2global(info):
    return _T(info["ego2global_translation"], info["ego2global_rotation"]) @ _T(info["lidar2ego_translation"], info["lidar2ego_rotation"])


def past_index(infos, n_back=3):
    by = collections.defaultdict(list)
    for i in infos:
        by[i["scene_token"]].append(i)
    out = {}
    for sc, L in by.items():
        L.sort(key=lambda r: r["timestamp"])
        for k, r in enumerate(L):
            out[r["token"]] = [L[k - m] if k - m >= 0 else None for m in range(1, n_back + 1)]
    return out


def track_disp(cur, past, j, cache=None):
    """반환 (dx, dy) 또는 None(과거 프레임 없음 / 같은 instance 없음)."""
    if past is None:
        return None
    inst = int(cur["instance_inds"][j])
    pin = np.asarray(past["instance_inds"])
    k = np.nonzero(pin == inst)[0]
    if len(k) == 0:
        return None
    pb = np.asarray(past["gt_boxes"], np.float64)[k[0]]
    Mc = lidar2global(cur); Mp = lidar2global(past)
    p = np.linalg.inv(Mc) @ (Mp @ np.array([pb[0], pb[1], pb[2], 1.0]))
    cb = np.asarray(cur["gt_boxes"], np.float64)[j]
    return float(cb[0] - p[0]), float(cb[1] - p[1])
