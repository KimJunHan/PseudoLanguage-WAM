# 수정(2026-12-03): 교사 v4H NAVSIM 판 — 새 파일(CPU 공용). nuScenes v4(tools/teacher_v4/gen_teacher_gt_v4.py)·v4H(build_head_gt_v4h.py)와
#   같은 규칙을 NAVSIM(OpenScene navtrain) 에 옮긴다. v2 NAVSIM 코드(tools/vla_teacher/navsim_*.py)·nuScenes v4/v4H 코드는 import 만(무수정).
"""NAVSIM v4 공용 부분.

좌표: v2 NAVSIM 교사 프레임(navsim_teacher_common.teacher_view: x_t = −y_e, y_t = x_e, yaw_t = yaw_e + π/2) 그대로 —
  텍스트 정답(Objects 의 x, y 와 More/Range/Track)과 머리 정답·카메라 광선이 모두 이 프레임이다.
프레임 간격: OpenScene 로그는 2 Hz(0.5 s). t−1.0 s = 같은 로그에서 시각이 t−1.0 s 에 가장 가까운 프레임(|Δ−1.0 s| ≤ 0.25 s,
  실측은 navtrain 에서 2 프레임 앞 = 0.999–1.001 s). 없으면 가장 이른 실재 과거 프레임(t−0.5 s), 그것도 없으면 현재(v2·nuScenes v4 규칙).
물체 id: infos 의 instance_inds = 로그 단위 track_token 번호(tools/navsim/build_navsim_infos.py:145–148, 로그마다 새 사전)."""
import collections
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in ("tools/vla_teacher", "tools/vla_teacher_v3", "tools/teacher_v4"):
    if os.path.join(ROOT, _p) not in sys.path:
        sys.path.insert(0, os.path.join(ROOT, _p))
import common as C1  # noqa: E402
import common_v2 as V  # noqa: E402
import navsim_teacher_common as N  # noqa: E402
import geom_v4 as GV  # noqa: E402

NAVTRAIN_PKL = "/home1/irteam/data-vol1/nas_mirror/nuscenes_original_junhan/phd_thesis/navsim/infos/navsim_20261019/navsim_navtrain.pkl"
#   = v2 NAVSIM 교사 GT 생성에 쓴 infos(stats_navtrain.json 'infos' 의 /mnt/nas2/ → nas_mirror/, sft_common.PATH_PREFIX_MAP 과 같은 대응)
OUT_DIR = os.path.join(ROOT, "data/vla_teacher/v4h_navsim")
CAMS = tuple(N.CAMS)                 # ("CAM_L0", "CAM_F0", "CAM_R0") — v2 NAVSIM 교사와 같은 집합·순서
SRC_W, SRC_H = 1920, 1080            # OpenScene 원본(실측 PIL size)
DT_TARGET, DT_TOL = 1.0, 0.25
HEAD_R_MAX = 50.0                    # nuScenes 머리 정답과 같은 상한
HEAD_CLASSES = list(N.NAV_TEACHER_CLASSES)   # car pedestrian bicycle traffic_cone barrier czone_sign generic_object (7)


def rot_xy(a):
    return N._rot_xy(a)


def ROT3():
    """NAVSIM 라이다 → 교사 프레임 3×3(z 축 +90°): (x, y, z) → (−y, x, z)."""
    return np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def l2g(info):
    return np.asarray(info["ego2global"], np.float64) @ np.asarray(info["lidar2ego"], np.float64)


def log_index(infos):
    """{token: (같은 로그 프레임 목록(시각순), 위치)}"""
    by = collections.defaultdict(list)
    for i in infos:
        by[i["log_name"]].append(i)
    out = {}
    for L in by.values():
        L.sort(key=lambda r: r["timestamp"])
        for k, r in enumerate(L):
            out[r["token"]] = (L, k)
    return out


def past_frames(idx, token):
    """→ (t−1.0 s 프레임 또는 None, 영상용 과거 프레임, 영상 출처 'dt1.0'|'earliest'|'current', 실제 Δt 초)."""
    L, k = idx[token]
    t = L[k]["timestamp"]
    best, bd = None, None
    for j in range(k - 1, -1, -1):
        d = (t - L[j]["timestamp"]) * 1e-6
        if d > DT_TARGET + DT_TOL:
            break
        if abs(d - DT_TARGET) <= DT_TOL and (bd is None or abs(d - DT_TARGET) < abs(bd - DT_TARGET)):
            best, bd = L[j], d
    if best is not None:
        return best, best, "dt1.0", bd
    # 1.0 s 프레임 없음: 가장 이른 실재 과거 프레임(0 < Δ < 1.0 s, 연속 구간 0.75 s 간격 안)
    ear = None
    for j in range(k - 1, -1, -1):
        if (L[j + 1]["timestamp"] - L[j]["timestamp"]) * 1e-6 > 0.75 or (t - L[j]["timestamp"]) * 1e-6 >= DT_TARGET:
            break
        ear = L[j]
    if ear is not None:
        return None, ear, "earliest", (t - ear["timestamp"]) * 1e-6
    return None, L[k], "current", 0.0


def track_disp(cur, past, j):
    """현재 상자 j 와 같은 instance 의 t−1.0 s 중심을 현재 라이다 → 교사 프레임으로 옮긴 (현재 − 과거) BEV 변위, 없으면 None."""
    if past is None:
        return None
    inst = int(cur["instance_inds"][j])
    k = np.nonzero(np.asarray(past["instance_inds"]) == inst)[0]
    if len(k) == 0:
        return None
    pb = np.asarray(past["gt_boxes"], np.float64)[k[0]]
    p = np.linalg.inv(l2g(cur)) @ (l2g(past) @ np.array([pb[0], pb[1], pb[2], 1.0]))
    cb = np.asarray(cur["gt_boxes"], np.float64)[j]
    d = rot_xy(np.array([cb[0] - p[0], cb[1] - p[1]]))
    return float(d[0]), float(d[1])


def v0_of(info):
    """v2 NAVSIM 생성기와 같은 값: ego_inputs 의 speed 와 그 대체값 모두 |(vx, vy)| (gen_teacher_gt_navsim.work)."""
    return float(np.hypot(*np.asarray(info["ego_status"], np.float64)[:2]))


def ranked_candidates(v, v0):
    """navsim_teacher_common.select_objects 와 같은 필터·같은 중요도 키로 모든 후보를 순위대로(절단 없음).
    rows[:8] 를 거리순 정렬하면 v2 선택과 같다(검사: gen 의 mismatch_v2_set)."""
    boxes = np.asarray(v["gt_boxes"], np.float64); names = np.asarray(v["gt_names"])
    vel = np.asarray(v["gt_velocity"], np.float64); inst = list(v["instance_inds"])
    if N.future_complete(v):
        path = np.concatenate([np.zeros((1, 2)), N.fut_cum(v)], 0)
    else:
        path = np.array([[0.0, 0.0], [0.0, max(3.0 * v0, V.STRAIGHT_MIN_LEN)]])
    vego = np.array([0.0, v0])
    rows = []
    for j in range(len(boxes)):
        name = str(names[j])
        if name not in N.NAV_TEACHER_CLASSES:
            continue
        x, y = float(boxes[j, 0]), float(boxes[j, 1])
        dist = (x * x + y * y) ** 0.5
        if dist > C1.OBJ_RANGE:
            continue
        vx, vy = float(vel[j, 0]), float(vel[j, 1])
        fin = bool(np.isfinite(vx) and np.isfinite(vy))
        if not fin:
            vx = vy = 0.0
        spd = (vx * vx + vy * vy) ** 0.5
        moving = spd >= C1.MOVING_TH
        p = np.array([x, y])
        cd = V._seg_dist(p, path)
        rr = float((p @ (np.array([vx, vy]) - vego)) / max(dist, 1e-6))
        ttc = dist / -rr if (moving and rr <= -V.CLOSING_MIN) else None
        if cd <= V.CORRIDOR_HALF:
            tier, key = 1, dist
        elif ttc is not None and ttc <= V.TTC_MAX:
            tier, key = 2, ttc
        elif name in N.VRU and dist <= V.VRU_RANGE:
            tier, key = 3, dist
        else:
            tier, key = 4, dist
        rows.append(dict(name=name, sector=C1.sector(C1.bearing_xy(x, y)), lat=V._r1(x), lon=V._r1(y), dist=round(dist, 1),
                         vel_sector=C1.sector(C1.bearing_xy(vx, vy)) if moving else None, speed=V._r1(spd) if moving else None,
                         vel_finite=fin, instance_ind=int(inst[j]), box_index=j, _k=(tier, key, dist), _d=dist))
    rows.sort(key=lambda r: r["_k"])
    return rows


def enrich_far(v, objs):
    """common_v3.enrich_far 와 같은 규칙(교사 프레임 v 위)."""
    boxes = np.asarray(v["gt_boxes"], np.float64); vel = np.asarray(v["gt_velocity"], np.float64)
    out = []
    for r in objs:
        r = {k: val for k, val in r.items() if k not in ("_k", "_d")}
        j = r["box_index"]; b = boxes[j]
        r["lat"] = V._r1c(b[0], -99.9, 99.9, "lat"); r["lon"] = V._r1c(b[1], -99.9, 99.9, "lon")
        r["length"] = V._r1c(b[3], 0.0, 99.9, "length"); r["width"] = V._r1c(b[4], 0.0, 99.9, "width")
        r["heading"] = None if r["name"] == "traffic_cone" else C1.sector(C1.bearing_xy(np.cos(b[6]), np.sin(b[6])))
        if r["vel_finite"]:
            spd = float(np.hypot(vel[j, 0], vel[j, 1]))
            r["motion"] = "moving" if spd >= C1.MOVING_TH else "static"
            r["speed"] = V._r1c(spd, 0.0, 99.9, "speed")
        else:
            r["motion"], r["speed"], r["vel_sector"] = "na", None, None
        out.append(r)
    return out


def fmt_far_object(r):
    """common_v3.fmt_far_object 와 같은 26 토큰 형식, 클래스 토큰만 NAVSIM 사전(<czone>·<obj> 도 1 토큰)."""
    s = N.CLS_TOK[r["name"]] + V.SEC_TOK[r["sector"]] + V._sn(r["lat"]) + V._sn(r["lon"]) + V._un(r["length"]) + V._un(r["width"])
    s += "<na>" if r["heading"] is None else V.HEAD_TOK[r["heading"]]
    if r["motion"] == "na":
        s += V._fill("<na>", 5)
    else:
        s += ("<static>" if r["motion"] == "static" else V.SEC_TOK[r["vel_sector"]]) + V._un(r["speed"])
    return s


# ---------------------------------------------------------------- 머리 정답(카메라 가시성·LiDAR 점)
def load_pcd_xyz(path):
    """OpenScene MergedPointCloud .pcd(v0.7, binary, x y z intensity lidar_info ring) → (n, 3) float64, 라이다 프레임."""
    with open(path, "rb") as f:
        hdr = {}
        while True:
            ln = f.readline()
            if not ln:
                raise ValueError(f"{path}: 머리말 끝 없음")
            s = ln.decode("ascii").strip()
            if not s or s.startswith("#"):
                continue
            k, *val = s.split()
            hdr[k] = val
            if k == "DATA":
                break
        if hdr["DATA"][0] != "binary" or hdr["FIELDS"] != ["x", "y", "z", "intensity", "lidar_info", "ring"] \
                or hdr["SIZE"] != ["4", "4", "4", "1", "1", "1"]:
            raise ValueError(f"{path}: 예상과 다른 pcd 형식 {hdr}")
        n = int(hdr["POINTS"][0])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "u1"), ("l", "u1"), ("r", "u1")])
        buf = f.read(n * dt.itemsize)
        if len(buf) != n * dt.itemsize:
            raise ValueError(f"{path}: 점 {n} 개 바이트 부족")
        a = np.frombuffer(buf, dt, count=n)
    return np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)


def points_in_boxes(P, boxes):
    """P (n,3), boxes (m,7 라이다 프레임, z = 중심) → (m,) 상자 안 점 수."""
    out = np.zeros(len(boxes), np.int64)
    if len(boxes) == 0:
        return out
    rmax = float(np.hypot(boxes[:, 0], boxes[:, 1]).max() + np.hypot(boxes[:, 3], boxes[:, 4]).max())
    P = P[np.hypot(P[:, 0], P[:, 1]) <= rmax + 1.0]
    for j, b in enumerate(boxes):
        d = P - b[:3]
        m = (np.abs(d[:, 0]) <= (b[3] + b[4])) & (np.abs(d[:, 1]) <= (b[3] + b[4]))
        d = d[m]
        c, s = math.cos(b[6]), math.sin(b[6])
        u = d[:, 0] * c + d[:, 1] * s; w = -d[:, 0] * s + d[:, 1] * c
        out[j] = int(((np.abs(u) <= b[3] / 2) & (np.abs(w) <= b[4] / 2) & (np.abs(d[:, 2]) <= b[5] / 2)).sum())
    return out


def box_corners(b):
    l, w, h, yaw = b[3], b[4], b[5], b[6]
    x = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * l / 2; y = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    z = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * h / 2
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([b[0] + x * c - y * s, b[1] + x * s + y * c, b[2] + z], 1)


def in_cam_fov(info, boxes, min_depth=0.1):
    """상자 8 꼭짓점 중 하나라도 전방 3 캠 어느 영상(1920×1080) 안에 깊이 > min_depth 로 투영되면 True(가림은 보지 않는다)."""
    out = np.zeros(len(boxes), bool)
    for c in CAMS:
        cm = info["cams"][c]
        R = np.asarray(cm["sensor2lidar_rotation"], np.float64); t = np.asarray(cm["sensor2lidar_translation"], np.float64)
        K = np.asarray(cm["cam_intrinsic"], np.float64)
        for j, b in enumerate(boxes):
            if out[j]:
                continue
            pc = (box_corners(b) - t) @ R          # 라이다 → 카메라: R^T (p − t)
            z = pc[:, 2]
            ok = z > min_depth
            if not ok.any():
                continue
            uv = (pc[ok] @ K.T)[:, :2] / z[ok, None]
            out[j] = bool(((uv[:, 0] >= 0) & (uv[:, 0] < SRC_W) & (uv[:, 1] >= 0) & (uv[:, 1] < SRC_H)).any())
    return out


def teacher_calib(info):
    """카메라 이름 → (sensor2teacher R (3,3), t (3,), K (3,3)) float32. 교사 프레임 = 라이다를 z 축 +90° 돌린 것(teacher_view 와 같음)."""
    Rz = ROT3()
    out = {}
    for c in CAMS:
        cm = info["cams"][c]
        out[c] = ((Rz @ np.asarray(cm["sensor2lidar_rotation"], np.float64)).astype(np.float32),
                  (Rz @ np.asarray(cm["sensor2lidar_translation"], np.float64)).astype(np.float32),
                  np.asarray(cm["cam_intrinsic"], np.float32))
    return out
