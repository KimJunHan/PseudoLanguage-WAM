# 신규(2026-12-03): 학습형 지도 사전 — 추가 등록 B.
# 수정(2026-12-03): 학습형 지도 사전 — 교사 영상(1600 × 900 → 896 × 448, 증강 없음)의 lidar2img 를 학생 증강(ResizeCropFlipImage) 전에 저장한다.
#   출력 teacher_l2i (6, 4, 4) float32, 카메라 순서 = 교사 CAM_ORDER(현재 프레임 영상 블록 순서), 행렬 = diag(sx, sy, 1, 1) · lidar2img(원본),
#   sx = 896 / 1600, sy = 448 / 900(교사 영상 크기 조정과 같은 비등방 축척). 학생 3 차원 증강(BBoxRotation)은 rot3d_range [0, 0] 이라 라이다 좌표 불변.
import os

import numpy as np
import torch
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES

CAM_ORDER = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]
SRC_W, SRC_H, IMG_W, IMG_H = 1600, 900, 896, 448


@PIPELINES.register_module()
class StashTeacherCamNusc(object):
    def __call__(self, results):
        names = [os.path.basename(os.path.dirname(p)) for p in results["img_filename"]]
        if sorted(names) != sorted(CAM_ORDER):
            raise RuntimeError(f"{results.get('token')}: 카메라 이름 {names}")
        shapes = [tuple(im.shape[:2]) for im in results["img"]] if "img" in results else []
        if shapes and any(s != (SRC_H, SRC_W) for s in shapes):
            raise RuntimeError(f"{results.get('token')}: 원본 영상 크기 {shapes} != {(SRC_H, SRC_W)}(증강 전에 놓아야 한다)")
        S = np.diag([IMG_W / SRC_W, IMG_H / SRC_H, 1.0, 1.0])
        l2i = np.stack([S @ np.asarray(results["lidar2img"][names.index(c)], np.float64) for c in CAM_ORDER]).astype(np.float32)
        results["teacher_l2i"] = DC(torch.from_numpy(l2i), stack=True)
        return results
