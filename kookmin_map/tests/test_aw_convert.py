"""aw_convert 검증: bench2drive_converter.py 의 GT 생성식으로 만든 박스를 base_link 로 되돌려 비교.

    python tests/test_aw_convert.py      (또는 pytest tests/)
"""
import math
import os
import sys

import numpy as np
from pyquaternion import Quaternion

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import aw_convert as A  # noqa: E402
import calib  # noqa: E402

WB = 2.85


def _b2d_box(px, py, pz, yaw_carla, spd, wlh=(1.9, 4.7, 1.5)):
    h = math.radians(-yaw_carla)                     # CARLA(left) → right-handed
    c = np.array([px, -py, pz])
    npc2ego = np.eye(4)
    npc2ego[:3, :3] = Quaternion(axis=[0, 0, 1], radians=h).rotation_matrix
    npc2ego[:3, 3] = c
    v2l = np.linalg.inv(calib.LIDAR2EGO) @ npc2ego
    yaw_local = math.atan2(v2l[1, 0], v2l[0, 0])
    lc = (np.linalg.inv(calib.LIDAR2EGO) @ np.r_[c, 1])[:3]
    w, l, hh = wlh                                   # converter(wlh, -yaw-π/2) → remap_box → [l,w,h, yaw_local]
    box = np.r_[lc, l, w, hh, yaw_local, spd * math.cos(yaw_local), spd * math.sin(yaw_local)]
    return box, h


def test_boxes_to_base():
    for px, py, pz, yc, spd in [(10, 3, 0.8, 30, 5), (25, -4, 0.7, -120, 3), (-8, 1, 0.9, 180, 0)]:
        box, h = _b2d_box(px, py, pz, yc, spd)
        o = A.boxes_to_base(box, WB)[0]
        assert np.allclose([o["x"], o["y"], o["z"]], [px + WB / 2, -py, pz])
        assert abs(A.wrap(o["yaw"] - h)) < 1e-9
        assert np.allclose([o["vx"], o["vy"]], [spd * math.cos(h), spd * math.sin(h)])
        assert np.allclose([o["length"], o["width"], o["height"]], [4.7, 1.9, 1.5])


def test_calib_from_tf_matches_default():
    Tbe = np.eye(4)
    Tbe[0, 3] = -WB / 2
    T = {c: np.linalg.inv(calib.cam2ego(**calib.DEFAULT_CAMS[c])) @ Tbe for c in calib.CAMERA}
    K = {c: calib.cam2img(calib.DEFAULT_CAMS[c]["fov"])[:3, :3] for c in calib.CAMERA}
    cb, ref = A.calib_from_tf(T, K, WB), calib.build()
    for c in calib.CAMERA:
        assert np.allclose(cb["lidar2img"][c], ref["lidar2img"][c], atol=1e-6)


def test_mirror_fixes_carla_sensor_kit_tf():
    """carla_sensor_kit 재현: yaml(CARLA 좌표 y=오른쪽)을 ROS TF 로 그대로 읽으면 측면 카메라가 좌우 반전된다.
    mirror_link_pose 로 반사하면 B2D 기본 calib 과 일치해야 한다."""
    R_lo = np.eye(4)                                   # camera_link → camera_optical_link (x fwd → z)
    R_lo[:3, :3] = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    K = {c: calib.cam2img(calib.DEFAULT_CAMS[c]["fov"])[:3, :3] for c in calib.CAMERA}
    T_fixed, T_raw = {}, {}
    for c in calib.CAMERA:
        d = calib.DEFAULT_CAMS[c]
        T_bl = np.eye(4)                               # yaml 값(CARLA y, yaw)을 ROS 로 그대로 해석한 TF
        T_bl[:3, :3] = Quaternion(axis=[0, 0, 1], degrees=d["yaw"]).rotation_matrix
        T_bl[:3, 3] = [d["x"] + WB / 2, d["y"], d["z"]]
        T_raw[c] = np.linalg.inv(T_bl @ R_lo)
        T_fixed[c] = np.linalg.inv(A.mirror_link_pose(T_bl) @ R_lo)
    ref = calib.build()
    fixed, raw = A.calib_from_tf(T_fixed, K, WB), A.calib_from_tf(T_raw, K, WB)
    for c in calib.CAMERA:
        assert np.allclose(fixed["lidar2img"][c], ref["lidar2img"][c], atol=1e-6), c
        side = c not in ("CAM_FRONT", "CAM_BACK")
        assert side == (not np.allclose(raw["lidar2img"][c], ref["lidar2img"][c], atol=1e-3)), c


def test_tf_to_matrix_and_base_to_map():
    q = Quaternion(axis=[0.3, -0.5, 0.8], radians=1.1)
    assert np.allclose(A.tf_to_matrix((1, 2, 3), (q.x, q.y, q.z, q.w))[:3, :3], q.rotation_matrix)
    m = A.base_to_map([dict(x=10, y=0, z=0, yaw=0, vx=1, vy=0, length=1, width=1, height=1)],
                      (100, 50), math.pi / 2)[0]
    assert np.allclose([m["x"], m["y"], m["yaw"], m["vx"], m["vy"]], [100, 60, math.pi / 2, 0, 1])


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
