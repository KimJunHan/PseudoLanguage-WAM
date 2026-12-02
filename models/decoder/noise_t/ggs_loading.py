# 신규(2026-12-01): GGS 교사 기하 로더(docs/ggs_planner_design_20261201.md §3.6). 기존 파이프라인 무수정.
#   npz(tools/navsim/ggs/build_teacher_geom.py 산출: tokens, obj (n,8,16), mp (n,17) — teacher_answers.encode 규약, 교차 적합 교사)에서
#   표본 token 의 교사 기하를 teacher_geom_obj / teacher_geom_map 으로 넣는다.
#   source='real'  : 이 token 의 교사
#   source='donor' : 섞기 대조 — 공여 표(T2 와 같은 형식·규칙: 로그 단위 Sattolo 순열, 고정점 없음, checks.ok 필수)의 공여 token 교사.
#                    은닉 토큰 공여(LoadTeacherDonorNavsim)와 같은 표를 쓰면 기하·슬롯 토큰이 같은 공여 장면에서 온다.
#   'off' 군은 로더가 아니라 머리(teacher_source='off')가 교사 Gaussian 을 모두 무효로 둔다(입력 모양은 같게 real 을 읽음).
#   표에 없는 token 은 예외(건너뛰지 않음).
import json

import numpy as np
from mmdet.datasets.builder import PIPELINES

__all__ = ["LoadTeacherGeomNavsim"]


@PIPELINES.register_module()
class LoadTeacherGeomNavsim:
    def __init__(self, geom_file, source="real", donor_map=None):
        assert source in ("real", "donor"), source
        z = np.load(geom_file, allow_pickle=False)
        toks = z["tokens"].astype(str)
        self.idx = {t: i for i, t in enumerate(toks)}
        if len(self.idx) != len(toks):
            raise ValueError(f"LoadTeacherGeomNavsim: {geom_file} 에 중복 token")
        self.obj = z["obj"].astype(np.float32)
        self.mp = z["mp"].astype(np.float32)
        if self.obj.shape[1:] != (8, 16) or self.mp.shape[1:] != (17,):
            raise ValueError(f"LoadTeacherGeomNavsim: 모양 obj {self.obj.shape} mp {self.mp.shape}")
        self.source = source
        self.donor = None
        if source == "donor":
            if donor_map is None:
                raise ValueError("LoadTeacherGeomNavsim: donor 는 donor_map 필요")
            with open(donor_map) as f:
                m = json.load(f)
            if not m.get("checks", {}).get("ok", False):
                raise ValueError(f"LoadTeacherGeomNavsim: {donor_map} 검사 통과 기록이 없다")
            self.donor = m["donor"]

    def __call__(self, input_dict):
        tok = input_dict.get("token")
        src = tok
        if self.source == "donor":
            if tok not in self.donor:
                raise KeyError(f"LoadTeacherGeomNavsim: 공여 표에 {tok} 가 없다")
            src = self.donor[tok]
            if src == tok:
                raise RuntimeError(f"LoadTeacherGeomNavsim: 고정점 {tok}")
        if src not in self.idx:
            raise KeyError(f"LoadTeacherGeomNavsim: 교사 기하 npz 에 {src} 가 없다")
        i = self.idx[src]
        input_dict["teacher_geom_obj"] = self.obj[i].copy()
        input_dict["teacher_geom_map"] = self.mp[i].copy()
        input_dict["teacher_geom_src"] = src
        return input_dict
