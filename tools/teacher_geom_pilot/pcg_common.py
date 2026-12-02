# 수정(2026-11-25): 사용자 지시 "교사 기하 개선 사전 시험" — 새 파일. 카메라별 접지(grounding) 교사(PCG) 공통 모듈.
"""카메라별 접지 교사(Per-Camera Grounding, PCG) 답 형식·정답 생성·파서·3D 복원.

설계 근거(docs/teacher_geometry_pilot_20261125.md §2): 현 교사는 (1) 표본당 8 칸(GT 25 개/표본 → 상한 재현율 0.29),
(2) 6 캠 280×504 입력(방위 오차 중앙 4.4° ≈ 병합 패치 1 개), (3) 자차 좌표 m 를 직접 써야 해 다중 카메라 기하를 언어 모델이
풀어야 한다. PCG 는 카메라 한 장(더 높은 해상도)마다, 거기 보이는 물체를 개수 제한 없이 Qwen2-VL 사전학습 접지 형식
(<|object_ref_start|>이름<|object_ref_end|><|box_start|>(x1,y1),(x2,y2)<|box_end|>, 0–1000 정규화 정수)으로 쓰고,
이어서 3D 중심의 영상 투영점 c(u,v)(같은 0–1000 정수)와 카메라 광축 깊이 dZZ.Z(m)를 쓴다. 3D 중심은 카메라 보정값
(학생도 쓰는 내부·외부 행렬)으로 결정적으로 복원한다. LiDAR·레이더는 추론에 쓰지 않는다(GT 는 SFT 정답에만).

한 줄(물체 하나):  <|object_ref_start|>car<|object_ref_end|><|box_start|>(412,455),(497,540)<|box_end|> c(455,500) d23.4
줄 순서: 깊이 오름차순(같으면 u). 물체가 없으면 답 = "none".
"""
import re

import numpy as np

CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
           "pedestrian", "traffic_cone"]
NAME = {"car": "car", "truck": "truck", "construction_vehicle": "construction vehicle", "bus": "bus",
        "trailer": "trailer", "barrier": "barrier", "motorcycle": "motorcycle", "bicycle": "bicycle",
        "pedestrian": "pedestrian", "traffic_cone": "traffic cone"}
INV_NAME = {v: k for k, v in NAME.items()}
CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
CAM_TEXT = {"CAM_FRONT": "front", "CAM_FRONT_LEFT": "front-left", "CAM_FRONT_RIGHT": "front-right",
            "CAM_BACK_LEFT": "back-left", "CAM_BACK": "back", "CAM_BACK_RIGHT": "back-right"}
IMG_W, IMG_H = 1600, 900
OBJ_RANGE = 55.0         # m, 자차(라이다) BEV 거리 — 현 교사 정답 규칙(common_v2.OBJ_RANGE)과 같음
MIN_DEPTH = 0.5          # m, 카메라 광축 깊이 하한(중심이 카메라 앞)
MAX_DEPTH = 99.9         # 'dZZ.Z' 형식 상한(55 m BEV 안이면 넘지 않음 — 넘으면 생성 실패로 예외)
MERGE_DIST = 1.5         # m, 카메라 겹침 중복 병합(같은 클래스, BEV) — 사전 고정

PROMPT = ("This is the {cam} camera image of a car's surround-view rig. List every car, truck, construction vehicle, bus, "
          "trailer, barrier, motorcycle, bicycle, pedestrian and traffic cone whose 3D center is visible in this image "
          "and lies within 55 m of the ego vehicle, nearest first, one per line. For each object give its 2D box, the "
          "image position c(u,v) of its 3D box center (both in 0-1000 image coordinates) and the depth d of the 3D center "
          "along the camera axis in meters with one decimal. Answer 'none' if there is no such object.")

LINE_RE = re.compile(r"^<\|object_ref_start\|>([a-z ]+)<\|object_ref_end\|><\|box_start\|>\((\d{1,4}),(\d{1,4})\),"
                     r"\((\d{1,4}),(\d{1,4})\)<\|box_end\|> c\((\d{1,4}),(\d{1,4})\) d(\d{1,2}\.\d)$")


def norm1000(x, size):
    return int(min(1000, max(0, round(1000.0 * x / size))))


def box_corners(box):
    """box (x,y,z,l,w,h,yaw) 라이다 좌표(z = 상자 중심 — nuscenes_converter 가 devkit Box.center 를 그대로 씀) → (8,3)."""
    x, y, z, l, w, h, yaw = [float(v) for v in box[:7]]
    dx = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * l / 2
    dy = np.array([1, -1, -1, 1, 1, -1, -1, 1]) * w / 2
    dz = np.array([-1, -1, 1, 1, -1, -1, 1, 1]) * h / 2
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([x + c * dx - s * dy, y + s * dx + c * dy, z + dz], 1)


def box_center(box):
    """3D 중심(라이다) = gt_boxes[:3] (상자 중심)."""
    return np.asarray(box[:3], np.float64)


def lidar2cam(cam):
    R = np.asarray(cam["sensor2lidar_rotation"], np.float64); t = np.asarray(cam["sensor2lidar_translation"], np.float64)
    return R, t


def to_cam(p_lidar, cam):
    R, t = lidar2cam(cam)
    return (np.atleast_2d(p_lidar) - t) @ R        # = R^T (p - t), 행 벡터


def to_lidar(p_cam, cam):
    R, t = lidar2cam(cam)
    return np.atleast_2d(p_cam) @ R.T + t


def objects_for_cam(info, cam_name):
    """정답: 이 카메라에 3D 중심이 보이는 GT 물체(10 클래스, LiDAR 점 ≥ 1, BEV ≤ 55 m). 반환 list(dict), 깊이 오름차순."""
    cam = info["cams"][cam_name]
    K = np.asarray(cam["cam_intrinsic"], np.float64)
    gb = np.asarray(info["gt_boxes"]); gn = np.asarray(info["gt_names"]); npts = np.asarray(info["num_lidar_pts"])
    out = []
    for j in range(len(gb)):
        if gn[j] not in CLASSES or not npts[j] >= 1 or np.hypot(gb[j, 0], gb[j, 1]) > OBJ_RANGE:
            continue
        pc = to_cam(box_center(gb[j]), cam)[0]
        if pc[2] < MIN_DEPTH:
            continue
        u = K[0, 0] * pc[0] / pc[2] + K[0, 2]; v = K[1, 1] * pc[1] / pc[2] + K[1, 2]
        if not (0 <= u < IMG_W and 0 <= v < IMG_H):
            continue
        cc = to_cam(box_corners(gb[j]), cam)
        cc = cc[cc[:, 2] > 0.1]
        uu = K[0, 0] * cc[:, 0] / cc[:, 2] + K[0, 2]; vv = K[1, 1] * cc[:, 1] / cc[:, 2] + K[1, 2]
        x1, x2 = np.clip([uu.min(), uu.max()], 0, IMG_W - 1); y1, y2 = np.clip([vv.min(), vv.max()], 0, IMG_H - 1)
        d = round(float(pc[2]), 1)
        if d > MAX_DEPTH:
            raise ValueError(f"깊이 {d} > {MAX_DEPTH} (55 m BEV 안에서는 불가능 — 보정값 확인)")
        out.append(dict(cls=str(gn[j]), box_index=j, depth=float(pc[2]), d=d,
                        b=(norm1000(x1, IMG_W), norm1000(y1, IMG_H), norm1000(x2, IMG_W), norm1000(y2, IMG_H)),
                        c=(norm1000(u, IMG_W), norm1000(v, IMG_H))))
    out.sort(key=lambda o: (o["depth"], o["c"][0]))
    return out


def format_answer(objs):
    if not objs:
        return "none"
    return "\n".join(f"<|object_ref_start|>{NAME[o['cls']]}<|object_ref_end|><|box_start|>({o['b'][0]},{o['b'][1]}),"
                     f"({o['b'][2]},{o['b'][3]})<|box_end|> c({o['c'][0]},{o['c'][1]}) d{o['d']:.1f}" for o in objs)


def parse_answer(text):
    """반환 (objs, n_bad_lines). 형식이 틀린 줄은 버리지 않고 개수를 센다(평가에서 보고 — 그 물체는 없는 것으로 채점)."""
    text = text.strip()
    if text == "none":
        return [], 0
    objs, bad = [], 0
    for ln in text.split("\n"):
        m = LINE_RE.match(ln.strip())
        if not m or m.group(1) not in INV_NAME:
            bad += 1
            continue
        g = [int(m.group(k)) for k in range(2, 8)]
        if max(g) > 1000:
            bad += 1
            continue
        objs.append(dict(cls=INV_NAME[m.group(1)], b=tuple(g[:4]), c=tuple(g[4:6]), d=float(m.group(8))))
    return objs, bad


def lift(objs, cam):
    """(u,v,깊이) → 라이다 3D 중심. 반환 (N,3)."""
    if not objs:
        return np.zeros((0, 3))
    K = np.asarray(cam["cam_intrinsic"], np.float64)
    pts = []
    for o in objs:
        u = o["c"][0] / 1000.0 * IMG_W; v = o["c"][1] / 1000.0 * IMG_H; z = o["d"]
        pts.append([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z])
    return to_lidar(np.array(pts), cam)


def merge_cams(per_cam):
    """per_cam: list of (cls list, (N,3) lidar). 카메라 겹침 중복을 같은 클래스·BEV MERGE_DIST 안 탐욕 병합(평균).
    반환 (cls array, (M,3))."""
    cls = [c for cs, _ in per_cam for c in cs]
    if not cls:
        return np.zeros(0, "U32"), np.zeros((0, 3))
    P = np.concatenate([p for _, p in per_cam if len(p)], 0)
    cam_id = np.concatenate([np.full(len(cs), k) for k, (cs, _) in enumerate(per_cam)])
    cls = np.array(cls)
    used = np.zeros(len(cls), bool); oc, op = [], []
    order = np.argsort(np.hypot(P[:, 0], P[:, 1]), kind="stable")
    for i in order:
        if used[i]:
            continue
        grp = [i]; used[i] = True
        for j in order:
            if used[j] or cls[j] != cls[i] or cam_id[j] == cam_id[i] or any(cam_id[j] == cam_id[g] for g in grp):
                continue
            if np.hypot(*(P[j, :2] - P[i, :2])) <= MERGE_DIST:
                grp.append(j); used[j] = True
        oc.append(cls[i]); op.append(P[grp].mean(0))
    return np.array(oc), np.array(op)
