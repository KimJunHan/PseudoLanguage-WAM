# 신규(2026-12-02): Teacher-Splatted Selective Diffusion(docs/teacher_splatted_diffusion_20261202.md) — 교사 Gaussian 장(잡음용) 만들기·섞기. CPU(numpy).
#   물체 Gaussian = GGS-R 교사 장(tools/nusc_ggs_rerank/ggs_field.py teacher_field, 무수정 import)의 물체 칸 8 개 그대로
#     (위치 obj_xy_cal, 공분산 = 교사 상자 + 교사 거리 오차/확신도, 성장 sig_fut, 불투명도 obj_conf, 속도 = 교사 텍스트 속도).
#   지도 = 교사 지도 답 단면(y = 0/10/20 m) × 선 4 개(div_l, div_r, bnd_l, bnd_r) → 이웃 단면을 잇는 선분 2 개씩 = 8 선분(점 2 개 폴리라인),
#     가중치 = 두 끝 단면이 모두 유효하면 교사 지도 Gaussian 불투명도 σ(map_logit0)(차선 0.526 / 경계 0.441), 아니면 0.
#     좌표 규약은 ggs_field 와 같다(라이다 x 오른쪽·y 전방, 왼쪽 = −x).
#   섞기(H/S 군): 장면 단위 Sattolo 순환 순열(고정점 없음) — 장면 i 의 p 번째 표본은 공여 장면 π(i) 의 min(p, 길이−1) 번째 표본의 장을 받는다.
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.nusc_ggs_rerank import ggs_field as GF  # noqa: E402

N_LINE = 8


def nusc_lines(tokens, geom_path=GF.GEOM, calib_path=GF.CALIB):
    import json
    g = np.load(geom_path)
    c = json.load(open(calib_path))["calib"]
    pos = {t: i for i, t in enumerate(g["tokens"])}
    miss = [t for t in tokens if t not in pos]
    if miss:
        raise RuntimeError(f"교사 기하 없음 {len(miss)} 개(예: {miss[:3]})")
    ix = np.array([pos[t] for t in tokens])
    mp, mv = g["map"][ix].astype(np.float64), g["map_valid"][ix].astype(bool)
    n = len(ix)
    lat = mp[:, 3:15].reshape(n, 3, 4); lv = mv[:, 3:15].reshape(n, 3, 4) & np.isfinite(lat)
    sgn = np.array([-1.0, 1.0, -1.0, 1.0])
    yy = np.array([0.0, 10.0, 20.0])
    px = np.nan_to_num(lat) * sgn                                   # (n, 3, 4)
    isb = np.array([0, 0, 1, 1], bool)
    op = 1 / (1 + np.exp(-np.where(isb, c["map_logit0"][1], c["map_logit0"][0])))   # (4,)
    pts = np.zeros((n, 4, 2, 2, 2)); w = np.zeros((n, 4, 2))
    for s in range(2):
        pts[:, :, s, 0, 0] = px[:, s]; pts[:, :, s, 0, 1] = yy[s]
        pts[:, :, s, 1, 0] = px[:, s + 1]; pts[:, :, s, 1, 1] = yy[s + 1]
        w[:, :, s] = np.where(lv[:, s] & lv[:, s + 1], op[None], 0.0)
    return pts.reshape(n, N_LINE, 2, 2).astype(np.float32), w.reshape(n, N_LINE).astype(np.float32)


def nusc_field(tokens):
    """tokens 순서의 잡음용 교사 장(numpy dict). 교사 답 없는 token 은 예외."""
    f = GF.teacher_field(list(tokens))
    obj = (f["slot"] < GF.K_OBJ) & f["valid"]                       # 물체 칸(앞→뒤 정렬 뒤 위치가 섞여 있음)
    n = len(tokens)
    o = np.zeros((n, GF.K_OBJ), np.int64)
    ov = np.zeros((n, GF.K_OBJ), bool)
    for i in range(n):
        k = np.where(f["slot"][i] < GF.K_OBJ)[0]
        assert len(k) == GF.K_OBJ, len(k)
        o[i] = k; ov[i] = obj[i, k]
    tk = lambda x: np.take_along_axis(x, o.reshape(o.shape + (1,) * (x.ndim - 2)), 1)  # noqa: E731
    lp, lw = nusc_lines(tokens)
    return dict(obj_mean0=tk(f["mean0"]), obj_vel=tk(f["vel"]), obj_cov0=tk(f["cov0"]), obj_grow=tk(f["grow"]),
                obj_op=tk(f["op"]), obj_valid=ov, line_pts=lp, line_w=lw)


def empty_like(fld):
    out = {k: np.zeros_like(v) for k, v in fld.items()}
    out["obj_cov0"][:] = np.eye(2, dtype=np.float32)
    return out


def sattolo(n, seed=0):
    rng = np.random.RandomState(seed)
    p = np.arange(n)
    for i in range(n - 1, 0, -1):
        j = rng.randint(0, i)          # j ∈ [0, i) → 순환 하나(고정점 없음)
        p[i], p[j] = p[j], p[i]
    return p


def scene_shuffle_rows(scenes, seed=0):
    """scenes: 표본별 장면 id(같은 장면은 연속). 반환 공여 행 번호(장면 Sattolo, 장면 안 위치 맞춤)."""
    scenes = list(scenes)
    order, start, length = [], {}, {}
    for i, s in enumerate(scenes):
        if s not in start:
            order.append(s); start[s] = i; length[s] = 0
        length[s] += 1
    perm = sattolo(len(order), seed)
    donor_scene = {order[i]: order[perm[i]] for i in range(len(order))}
    rows = np.empty(len(scenes), np.int64)
    for i, s in enumerate(scenes):
        p = i - start[s]; ds = donor_scene[s]
        rows[i] = start[ds] + min(p, length[ds] - 1)
    return rows


def take(fld, rows):
    return {k: v[rows] for k, v in fld.items()}


def to_torch(fld, row, dev):
    import torch
    return {k: torch.as_tensor(v[row:row + 1], device=dev) for k, v in fld.items()}
