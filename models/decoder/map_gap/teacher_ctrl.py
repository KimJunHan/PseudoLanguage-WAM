# 수정(2026-12-01): 사용자 결정 "지도 개선 후보 C1 진행 — B / G / G-shuf / G-off 대조 필수" — 새 파일(기존 로더 무수정, 상속).
#   TeacherCamMatNusc      : 교사 영상(원본 1600×900, 캐시 캠 순서)으로 가는 라이다→화소 투영 행렬 6 개를 results['teacher_l2i'] 로 남긴다.
#                            ResizeCropFlipImage(화소 변환을 lidar2img 에 곱함)보다 **앞에** 둬야 한다 — 뒤에 두면 즉시 실패.
#                            3D 회전 증강(rotate_3d ≠ 0)은 지원하지 않는다(nuScenes config rot3d_range = [0, 0]) — 0 이 아니면 즉시 실패.
#   LoadTeacherCacheNuscCtrl: 교사 대조 갈래용 로더. mode
#                            'shuffle' : 장면 단위 어긋남(Sattolo 순열, 고정점 0) 표 map_file 의 공여 표본 캐시를 읽는다(내용만 다른 장면, 길이·유형·기하 같음).
#                            'zero'    : 교사 은닉 값을 0 으로(같은 길이·마스크·유형). = 교사 내용 끔, 기하 편향·유형 임베딩은 남음.
#                            표는 tools/map_gap/make_teacher_derangement.py 가 만든다(시드·장면 목록·검사 결과를 함께 기록).
import json

import numpy as np
import torch
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES

from ...encoder.vl_tokens_cache.loading import LoadTeacherCacheNusc
from .geo_attn import TEACHER_CAMS

__all__ = ["TeacherCamMatNusc", "LoadTeacherCacheNuscCtrl"]


@PIPELINES.register_module()
class TeacherCamMatNusc(object):
    def __call__(self, results):
        names = list(results["camera_names"])
        l2i = results["lidar2img"]
        if len(names) != 6 or sorted(names) != sorted(TEACHER_CAMS):
            raise ValueError(f"TeacherCamMatNusc: 캠 이름 {names}")
        imgs = results.get("img")
        if imgs is not None:
            for im in imgs:
                if tuple(im.shape[:2]) != (900, 1600):
                    raise RuntimeError(f"TeacherCamMatNusc: 영상 크기 {im.shape[:2]} != (900, 1600) — ResizeCropFlipImage 앞에 둘 것")
        aug = results.get("aug_config") or {}
        if float(aug.get("rotate_3d", 0.0)) != 0.0:
            raise NotImplementedError("TeacherCamMatNusc: rotate_3d ≠ 0 은 지원하지 않는다")
        mats = np.stack([np.asarray(l2i[names.index(c)], dtype=np.float64) for c in TEACHER_CAMS]).astype(np.float32)
        results["teacher_l2i"] = DC(torch.from_numpy(mats), stack=True, pad_dims=None)
        return results


@PIPELINES.register_module()
class LoadTeacherCacheNuscCtrl(LoadTeacherCacheNusc):
    def __init__(self, mode, map_file=None, **kwargs):
        super().__init__(**kwargs)
        if mode not in ("shuffle", "zero"):
            raise ValueError(f"LoadTeacherCacheNuscCtrl: mode {mode}")
        self.mode = mode
        self.donor = None
        if mode == "shuffle":
            with open(map_file) as f:
                m = json.load(f)
            if not m.get("checks", {}).get("ok", False):
                raise ValueError(f"LoadTeacherCacheNuscCtrl: {map_file} 검사 통과 기록이 없다")
            self.donor = m["donor"]

    def __call__(self, input_dict):
        if self.mode == "shuffle":
            tok = input_dict.get("token")
            if tok not in self.donor:
                raise KeyError(f"LoadTeacherCacheNuscCtrl: 어긋남 표에 {tok} 가 없다")
            d = self.donor[tok]
            if d == tok:
                raise RuntimeError(f"LoadTeacherCacheNuscCtrl: 고정점 {tok}")
            input_dict["token"] = d
            try:
                out = super().__call__(input_dict)
            finally:
                input_dict["token"] = tok
            out["token"] = tok
            return out
        out = super().__call__(input_dict)
        h = out["qwen_hidden"].data
        out["qwen_hidden"] = DC(torch.zeros_like(h), stack=True, pad_dims=None)
        return out
