# 수정(2026-12-03): 교사 v4H NAVSIM 판 — 새 파일. nuScenes 머리(tools/teacher_v4h/head_v4h.py, 무수정·import 만)와 같은 구조·손실·짝,
#   NAVSIM 값만 다르다: 전방 3 캠(L0·F0·R0) → 현재 프레임 영상 토큰 3 × 16 × 32 = 1,536 개, 원본 1920×1080, 7 클래스(NAVSIM 교사 클래스).
"""RegHead3D(NAVSIM) = head_v4h.RegHead3D 그대로(쿼리 300, d 256, 6 층, 하위 머리·손실 가중 동일) + 카메라 임베딩 3 개.
광선 = 교사 프레임(라이다를 z 축 +90° 돌린 v2 NAVSIM 교사 좌표, common_v4_navsim.teacher_calib) 방향 + 카메라 원점."""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools/teacher_v4h"))
import head_v4h as H  # noqa: E402

CLASSES = ["car", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]  # = common_v4_navsim.HEAD_CLASSES
CAM_ORDER = ["CAM_L0", "CAM_F0", "CAM_R0"]
GRID_H, GRID_W, CELL = H.GRID_H, H.GRID_W, H.CELL
IMG_W, IMG_H, SRC_W, SRC_H = 896, 448, 1920, 1080
N_TOK = len(CAM_ORDER) * GRID_H * GRID_W     # 1,536
set_loss, decode, gt_to_device, laplace_nll, focal, match, W = H.set_loss, H.decode, H.gt_to_device, H.laplace_nll, H.focal, H.match, H.W


def cam_rays(calib):
    """head_v4h.cam_rays 와 같은 계산, NAVSIM 원본 크기·3 캠. → (1536, 6)."""
    jj, ii = np.meshgrid(np.arange(GRID_W), np.arange(GRID_H))
    u = (jj.reshape(-1) + 0.5) * CELL * SRC_W / IMG_W
    v = (ii.reshape(-1) + 0.5) * CELL * SRC_H / IMG_H
    out = []
    for c in CAM_ORDER:
        R, t, K = [np.asarray(x, np.float64) for x in calib[c]]
        d = np.linalg.inv(K) @ np.stack([u, v, np.ones_like(u)])
        d = (R @ d).T
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        out.append(np.concatenate([d, np.repeat(t[None], len(d), 0)], 1))
    return np.concatenate(out, 0).astype(np.float32)


class RegHead3D(H.RegHead3D):
    def __init__(self, d_in=1536, d=256, nh=8, ff=1024, n_layers=6, n_q=300, n_cls=len(CLASSES), seed=0):
        super().__init__(d_in=d_in, d=d, nh=nh, ff=ff, n_layers=n_layers, n_q=n_q, n_cls=n_cls, seed=seed)
        self.cam = nn.Embedding(len(CAM_ORDER), d)                  # 6 캠 임베딩 → 3 캠
        self.register_buffer("cam_id", torch.arange(len(CAM_ORDER)).repeat_interleave(GRID_H * GRID_W), persistent=False)


def current_frame_feats(hidden, input_ids, image_token_id, n_frames=2):
    """(B, L, D) → (B, 1536, D): 영상 토큰 중 마지막 3 장(prev_first 순서의 현재 프레임)."""
    out = []
    for b in range(hidden.shape[0]):
        pos = (input_ids[b] == image_token_id).nonzero(as_tuple=True)[0]
        if len(pos) != N_TOK * n_frames:
            raise ValueError(f"영상 토큰 {len(pos)} != {N_TOK * n_frames}")
        out.append(hidden[b, pos[-N_TOK:]])
    return torch.stack(out, 0)
