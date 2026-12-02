# 신규(2026-12-02): Teacher-Splatted Selective Diffusion — NAVSIM·B2D 교사 장(잡음용) 만들기(docs/teacher_splatted_diffusion_20261202.md §7).
#   교사 기하 = GGS 가 쓰는 교차 적합 교사 답 npz(teacher_answers.encode 규약 obj (n,8,16), mp (n,17), GGS 프레임 x 전방·y 왼쪽)와
#   train 겹 보정 calib(NAVSIM results/ggs_20261201/calib_teacher_geom.json, B2D results/ggs_b2d_20261201/calib_teacher_geom_b2d.json).
#   Gaussian 은 GGS 의 teacher_gaussians(models/decoder/noise_t/ggs_teacher.py, 무수정)를 그대로 부른다:
#     물체: 시각 0/1/2/3 s 위치 obj_knots, 공분산 = 상자 + 교사 거리 오차(cov3[:2,:2]), 미래 성장 σ_fut·τ(GGS 렌더와 같음),
#           불투명도 σ(obj_logit0[클래스, 거리 구간]), 유효 = 교사 칸 유효.
#     지도: map_mean3 단면(x = 0/10/20 m) × (div_l, div_r, bnd_l, bnd_r) → 이웃 단면 선분 8 개, 가중 σ(map_logit0)(두 끝 유효일 때).
#   좌표: NAVSIM 계획 프레임 = GGS 프레임(회전 없음, forward_axis 0). B2D 계획 프레임 = 라이다 x 오른쪽·y 전방 → (x_t, y_t) = (−y_e, x_e) 회전.
#   nuScenes 장(field.py, 선별 실행 중이라 수정 안 함)과 같은 키 + obj_knots, ego_speed.
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

SPEC = {
    "navsim": dict(geom="results/ggs_20261201/teacher_geom_navtrain.npz", calib="results/ggs_20261201/calib_teacher_geom.json", rot=False),
    "b2d": dict(geom="results/ggs_b2d_20261201/teacher_geom_b2d.npz", calib="results/ggs_b2d_20261201/calib_teacher_geom_b2d.json", rot=True),
}
R_B2D = np.array([[0.0, -1.0], [1.0, 0.0]])        # GGS(x 전방, y 왼쪽) → B2D 라이다(x 오른쪽, y 전방)


def plugin_module(name):
    """플러그인이 등록한 패키지 경로로 noise_t 하위 모듈을 import(레지스트리 이중 등록 방지)."""
    import importlib
    from mmcv.cnn.bricks.registry import PLUGIN_LAYERS
    par = PLUGIN_LAYERS.get("MapAlignedPlanTruncatedDiffusion")
    return importlib.import_module(par.__module__.rsplit(".", 1)[0] + "." + name)


class GeomTable:
    def __init__(self, dataset):
        sp = SPEC[dataset]
        z = np.load(sp["geom"])
        self.tokens = z["tokens"].astype(str)
        self.idx = {t: i for i, t in enumerate(self.tokens)}
        if len(self.idx) != len(self.tokens):
            raise ValueError("교사 기하 npz 중복 token")
        self.obj, self.mp = z["obj"], z["mp"]
        self.calib = json.load(open(sp["calib"]))["calib"]
        self.rot = sp["rot"]
        self.GT = plugin_module("ggs_teacher")

    def has(self, tok):
        return tok in self.idx

    def field(self, toks, ego_speed):
        """toks 순서의 장(numpy). 없는 token 은 예외."""
        import torch
        miss = [t for t in toks if t not in self.idx]
        if miss:
            raise KeyError(f"교사 기하 없음 {len(miss)} 개(예: {miss[:3]})")
        ix = np.array([self.idx[t] for t in toks])
        gs = self.GT.teacher_gaussians(torch.as_tensor(self.obj[ix], dtype=torch.float64), torch.as_tensor(self.mp[ix], dtype=torch.float64), self.calib)
        n = len(ix)
        knots = gs["obj_knots"].numpy()                                     # (n,8,4,2)
        cov = gs["obj_cov3"][..., :2, :2].numpy()
        op = 1.0 / (1.0 + np.exp(-gs["obj_logit0"].numpy()))
        valid = gs["obj_valid"].numpy().astype(bool)
        mm = gs["map_mean3"][..., :2].numpy().reshape(n, 3, 4, 2)
        mv = gs["map_valid"].numpy().reshape(n, 3, 4)
        mop = (1.0 / (1.0 + np.exp(-gs["map_logit0"].numpy()))).reshape(n, 3, 4)
        lp = np.zeros((n, 4, 2, 2, 2)); lw = np.zeros((n, 4, 2))
        for s in range(2):
            lp[:, :, s, 0] = mm[:, s]; lp[:, :, s, 1] = mm[:, s + 1]
            lw[:, :, s] = np.where(mv[:, s] & mv[:, s + 1], mop[:, s], 0.0)
        lp = lp.reshape(n, 8, 2, 2); lw = lw.reshape(n, 8)
        if self.rot:   # R_B2D 회전을 성분식으로(이 서버 OpenBLAS 행렬곱 오류 회피 — numpy matmul 을 쓰지 않음, common_b2d 12-02 진단)
            rotv = lambda v: np.stack([-v[..., 1], v[..., 0]], -1)  # noqa: E731  (x_t, y_t) = (−y_e, x_e)
            knots = rotv(knots); lp = rotv(lp)
            cxx, cxy, cyy = cov[..., 0, 0], cov[..., 0, 1], cov[..., 1, 1]
            cov = np.stack([np.stack([cyy, -cxy], -1), np.stack([-cxy, cxx], -1)], -2)   # R C Rᵀ
        grow = np.where(valid, float(self.calib["sig_fut"]), 0.0)
        for k, v in dict(knots=knots, cov=cov, lp=lp).items():
            if not np.isfinite(v).all():
                raise RuntimeError(f"교사 장 {k} 비유한")
        cov = np.where(valid[..., None, None], cov, np.eye(2))
        return dict(obj_knots=knots.astype(np.float32), obj_cov0=cov.astype(np.float32), obj_grow=grow.astype(np.float32),
                    obj_op=(op * valid).astype(np.float32), obj_valid=valid, line_pts=lp.astype(np.float32), line_w=lw.astype(np.float32),
                    ego_speed=np.asarray(ego_speed, np.float32).reshape(n))


def to_torch(fld, dev):
    import torch
    return {k: torch.as_tensor(v, device=dev) for k, v in fld.items()}
