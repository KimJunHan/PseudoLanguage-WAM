"""CARLA 카메라 설정 → HiP-AD(Bench2Drive) 입력 행렬 (lidar2cam, cam2img, lidar2img).

좌표계
- CARLA vehicle : x 전방, y 우측, z 상방 (left-handed), yaw + = 우회전, pitch + = 상향
- ego (B2D)     : x 전방, y 좌측, z 상방 (right-handed)  → y 부호만 반전
- lidar (B2D)   : LIDAR2EGO 로 정의 (x 우측, y 전방, z 상방, 원점 ego (−0.39, 0, 1.84))
- camera        : x 우측, y 하방, z 광축

HiP-AD agent 는 이 행렬을 상수(LIDAR2IMG 등)로 하드코딩한다.
→ 카메라를 바꿔도 모델은 기본 calib 을 받는다(실험 조건 A).
   이 모듈로 다시 계산해 넣으면 올바른 calib(조건 B).
"""
import math

import numpy as np

CAMERA = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
          "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]

# Bench2Drive 기본 센서 배치 (hipad_b2d_agent.py 와 동일)
DEFAULT_CAMS = {
    "CAM_FRONT":       dict(x=0.80,  y=0.0,   z=1.60, pitch=0.0, yaw=0.0,    fov=70),
    "CAM_FRONT_LEFT":  dict(x=0.27,  y=-0.55, z=1.60, pitch=0.0, yaw=-55.0,  fov=70),
    "CAM_FRONT_RIGHT": dict(x=0.27,  y=0.55,  z=1.60, pitch=0.0, yaw=55.0,   fov=70),
    "CAM_BACK":        dict(x=-2.0,  y=0.0,   z=1.60, pitch=0.0, yaw=180.0,  fov=110),
    "CAM_BACK_LEFT":   dict(x=-0.32, y=-0.55, z=1.60, pitch=0.0, yaw=-110.0, fov=70),
    "CAM_BACK_RIGHT":  dict(x=-0.32, y=0.55,  z=1.60, pitch=0.0, yaw=110.0,  fov=70),
}
IMG_W, IMG_H = 1600, 900

LIDAR2EGO = np.array([[0., 1., 0., -0.39],
                      [-1., 0., 0., 0.],
                      [0., 0., 1., 1.84],
                      [0., 0., 0., 1.]])


def cam2img(fov, w=IMG_W, h=IMG_H):
    f = w / (2.0 * math.tan(math.radians(fov) / 2.0))
    K = np.eye(4)
    K[0, 0] = K[1, 1] = f
    K[0, 2], K[1, 2] = w / 2.0, h / 2.0
    return K


def cam2ego(x, y, z, pitch, yaw, **_):
    """CARLA 장착 파라미터 → camera→ego(y-left) 4x4."""
    psi = -math.radians(yaw)          # y 반전 → yaw 부호 반전
    th = math.radians(pitch)
    d = np.array([math.cos(th) * math.cos(psi), math.cos(th) * math.sin(psi), math.sin(th)])
    up = np.array([-math.sin(th) * math.cos(psi), -math.sin(th) * math.sin(psi), math.cos(th)])
    right = np.cross(d, up)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, -up, d], axis=1)   # columns = cam x,y,z in ego
    T[:3, 3] = [x, -y, z]
    return T


def build(cams=None, w=IMG_W, h=IMG_H):
    """cams: {name: dict(x,y,z,pitch,yaw,fov)} → dict(lidar2cam, cam2img, lidar2img)."""
    cams = cams or DEFAULT_CAMS
    out = {"lidar2cam": {}, "cam2img": {}, "lidar2img": {}}
    for name in CAMERA:
        c = cams[name]
        l2c = np.linalg.inv(cam2ego(**c)) @ LIDAR2EGO
        K = cam2img(c["fov"], w, h)
        out["lidar2cam"][name] = l2c
        out["cam2img"][name] = K
        out["lidar2img"][name] = K @ l2c
    return out


def carla_to_lidar(T_world_vehicle, loc_world):
    """CARLA world 좌표 점(들) → B2D lidar 좌표. T_world_vehicle: ego actor transform 4x4(CARLA)."""
    p = np.atleast_2d(loc_world)
    p_h = np.c_[p, np.ones(len(p))]
    p_veh = (np.linalg.inv(T_world_vehicle) @ p_h.T).T          # CARLA vehicle frame
    p_ego = p_veh.copy()
    p_ego[:, 1] *= -1                                           # y-left
    return (np.linalg.inv(LIDAR2EGO) @ p_ego.T).T[:, :3]
