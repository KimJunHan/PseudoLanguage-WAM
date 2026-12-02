# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서(pseudo-sensor) BEV 정답.
#   실제 LiDAR·레이더는 **학습 정답으로만** 쓴다(추론은 카메라 + 언어만 — 논문의 카메라 단독 전제 유지).
#   정답은 학습 전에 한 번 만든다(tools/pseudo_sensor/build_bev_targets.py → data/nuscenes/pseudo_sensor_bev48/<token>.npy).
#   이유: 학습 중 매 표본 LiDAR 11 파일 + 레이더 30 파일을 NFS 에서 읽으면(loading_points.py 실측 표본당 0.6~2 s) 1 GPU 학습의
#   자료 대기가 늘고 GPU 사용률이 떨어진다. 정답은 (7, 48, 48) float16 = 32 KB/표본 하나다.
#   점 읽기는 융합 파이프라인 단계를 그대로 쓴다(LoadPointsFromFile → LoadPointsFromMultiSweepsFusion(10 sweep) /
#   LoadRadarPointsMultiSweeps(5 레이더 × 6 sweep) → PointsRangeFilterFusion). 좌표계 = 키프레임 LiDAR(GT 박스·lidar2img 와 같음).
#   BEV 증강 없음(rot3d_range [0,0], 파이프라인이 회전 ≠0 이면 즉시 실패) → 미리 만든 정답과 학습 표본이 어긋나지 않는다.
#
#   격자: 센서 토큰 비교(models/encoder/sensor_tokens/bev_tokenizer.py)와 같은 48×48, x·y ±51.2 m, 칸 2.133 m, 행 우선
#     (배열 [iy, ix], iy = y 축, ix = x 축, 토큰 번호 iy*48+ix).
#   채널(TARGET_CHANNELS 순서):
#     0 lidar_any   : 칸 안 LiDAR 점(10 sweep 누적, z ∈ [-5, 3) m) ≥ 1 개 → 1. 지면 포함 — "센서가 본 곳"(가시 영역).
#     1 lidar_obj   : z ≥ obj_z_min(기본 -1.4 m, LiDAR 좌표) 점 ≥ 1 개 → 1. nuScenes LiDAR 는 지면 위 약 1.84 m 라 평지 기준 지면 위
#                     약 0.44 m 이상 = 물체·구조물(차·사람·벽·식생). 경사로는 지면이 섞일 수 있다(문서에 한계로 적음).
#     2 lidar_zmax  : 칸 안 점의 최대 z [m] (lidar_any=1 인 칸만 의미, 나머지 0).
#     3 lidar_zmean : 칸 안 점의 평균 z [m] (같음).
#     4 radar_occ   : 칸 안 레이더 점(5 레이더 × 6 sweep, devkit 기본 필터) ≥ 1 개 → 1.
#     5 radar_vx    : 칸 안 레이더 점의 자차 운동 보상 속도(지면 기준) x 평균 [m/s], LiDAR 좌표(radar_occ=1 인 칸만).
#     6 radar_vy    : 같은 y 성분. 시선(radial) 속도는 칸 중심 방향 단위벡터와의 내적으로 평가 때 유도한다(metrics.py).
import json
import os

import numpy as np
import torch
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES

__all__ = ["TARGET_CHANNELS", "compute_bev_targets", "BuildPseudoSensorBEVTargets", "LoadPseudoSensorBEVTargets"]

TARGET_CHANNELS = ("lidar_any", "lidar_obj", "lidar_zmax", "lidar_zmean", "radar_occ", "radar_vx", "radar_vy")
DEFAULT_BEV_RANGE = (-51.2, -51.2, 51.2, 51.2)   # x0, y0, x1, y1
DEFAULT_GRID = (48, 48)                            # (H = y 칸 수, W = x 칸 수)
DEFAULT_OBJ_Z_MIN = -1.4


def _cell_index(xy, bev_range, grid):
    """(N,2) 미터 좌표 → (평탄 번호 iy*W+ix, 격자 안 여부). 반열린 구간 [x0, x1)."""
    x0, y0, x1, y1 = bev_range
    H, W = grid
    ix = np.floor((xy[:, 0] - x0) / ((x1 - x0) / W)).astype(np.int64)
    iy = np.floor((xy[:, 1] - y0) / ((y1 - y0) / H)).astype(np.int64)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    return iy * W + ix, ok


def compute_bev_targets(lidar_points, radar_points, bev_range=DEFAULT_BEV_RANGE, grid=DEFAULT_GRID,
                        obj_z_min=DEFAULT_OBJ_Z_MIN):
    """LiDAR (N,≥3) x,y,z,... / 레이더 (M,≥6) x,y,z,rcs,vx_comp,vy_comp,... → (7, H, W) float32 (채널은 TARGET_CHANNELS).

    점은 이미 키프레임 LiDAR 좌표계·범위 필터를 지난 것이다(격자 밖 점은 여기서도 버린다). 빈 입력이면 해당 센서 채널은 0."""
    H, W = grid
    L = H * W
    out = np.zeros((len(TARGET_CHANNELS), L), np.float64)
    lp = np.asarray(lidar_points, np.float64).reshape(-1, lidar_points.shape[-1] if len(lidar_points) else 3)
    if len(lp):
        idx, ok = _cell_index(lp[:, :2], bev_range, grid)
        idx, z = idx[ok], lp[ok, 2]
        cnt = np.bincount(idx, minlength=L).astype(np.float64)
        any_ = cnt > 0
        out[0] = any_
        out[1] = np.bincount(idx[z >= obj_z_min], minlength=L) > 0
        zmax = np.full(L, -np.inf)
        np.maximum.at(zmax, idx, z)
        out[2] = np.where(any_, zmax, 0.0)
        out[3] = np.where(any_, np.bincount(idx, weights=z, minlength=L) / np.maximum(cnt, 1), 0.0)
    rp = np.asarray(radar_points, np.float64).reshape(-1, radar_points.shape[-1] if len(radar_points) else 7)
    if len(rp):
        if rp.shape[1] < 6:
            raise ValueError(f"compute_bev_targets: 레이더 점은 ≥6 열(x,y,z,rcs,vx_comp,vy_comp) 이어야 한다: {rp.shape}")
        idx, ok = _cell_index(rp[:, :2], bev_range, grid)
        idx, v = idx[ok], rp[ok, 4:6]
        cnt = np.bincount(idx, minlength=L).astype(np.float64)
        occ = cnt > 0
        out[4] = occ
        out[5] = np.where(occ, np.bincount(idx, weights=v[:, 0], minlength=L) / np.maximum(cnt, 1), 0.0)
        out[6] = np.where(occ, np.bincount(idx, weights=v[:, 1], minlength=L) / np.maximum(cnt, 1), 0.0)
    if not np.isfinite(out).all():
        raise ValueError("compute_bev_targets: 비유한 값")
    return out.reshape(len(TARGET_CHANNELS), H, W).astype(np.float32)


@PIPELINES.register_module()
class BuildPseudoSensorBEVTargets(object):
    """(정답 생성 스크립트 전용) results[lidar_key], results[radar_key] → results['pseudo_sensor_target'] (7,H,W) float32."""

    def __init__(self, lidar_key="lidar_points", radar_key="radar_points", bev_range=DEFAULT_BEV_RANGE,
                 grid=DEFAULT_GRID, obj_z_min=DEFAULT_OBJ_Z_MIN):
        self.lidar_key, self.radar_key = lidar_key, radar_key
        self.bev_range, self.grid, self.obj_z_min = tuple(bev_range), tuple(grid), float(obj_z_min)

    def meta(self):
        return dict(channels=list(TARGET_CHANNELS), bev_range=list(self.bev_range), grid=list(self.grid),
                    obj_z_min=self.obj_z_min)

    def __call__(self, results):
        results["pseudo_sensor_target"] = compute_bev_targets(
            results[self.lidar_key], results[self.radar_key], self.bev_range, self.grid, self.obj_z_min)
        return results


@PIPELINES.register_module()
class LoadPseudoSensorBEVTargets(object):
    """미리 만든 정답 <root>/<token>.npy (7,H,W) float16 → results['pseudo_sensor_target'] DC(float32 텐서, 배치 쌓기).

    <root>/_meta.json 의 채널·격자·범위가 기대와 다르면 즉시 실패한다(조용한 불일치 금지). 파일 누락도 즉시 실패(건너뛰기 금지)."""

    def __init__(self, root, bev_range=DEFAULT_BEV_RANGE, grid=DEFAULT_GRID, obj_z_min=DEFAULT_OBJ_Z_MIN,
                 check_meta=True):
        self.root = root
        self.grid = tuple(grid)
        self.expect = dict(channels=list(TARGET_CHANNELS), bev_range=[float(v) for v in bev_range],
                           grid=list(self.grid), obj_z_min=float(obj_z_min))
        self._meta_checked = not check_meta

    def _check_meta(self):
        mp = os.path.join(self.root, "_meta.json")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"LoadPseudoSensorBEVTargets: {mp} 가 없다(tools/pseudo_sensor/build_bev_targets.py 산출)")
        with open(mp) as f:
            meta = json.load(f)
        for k, v in self.expect.items():
            got = meta.get(k)
            if isinstance(v, list):
                ok = isinstance(got, list) and len(got) == len(v) and all(
                    (a == b) if isinstance(a, str) else abs(float(a) - float(b)) < 1e-6 for a, b in zip(v, got))
            else:
                ok = got is not None and abs(float(got) - float(v)) < 1e-6
            if not ok:
                raise ValueError(f"LoadPseudoSensorBEVTargets: {mp} 의 {k}={got!r}, 기대 {v!r}")
        self._meta_checked = True

    def __call__(self, results):
        if not self._meta_checked:
            self._check_meta()
        tok = results.get("token")
        if tok is None:
            raise RuntimeError("LoadPseudoSensorBEVTargets: results 에 token 이 없다")
        p = os.path.join(self.root, f"{tok}.npy")
        if not os.path.exists(p):
            raise FileNotFoundError(f"가상 센서 정답 누락: {p}")
        t = np.load(p)
        if t.shape != (len(TARGET_CHANNELS),) + self.grid or not np.isfinite(t).all():
            raise ValueError(f"가상 센서 정답 형식 오류: {p} {t.shape} {t.dtype}")
        results["pseudo_sensor_target"] = DC(torch.from_numpy(t.astype(np.float32)), stack=True, pad_dims=None)
        return results
