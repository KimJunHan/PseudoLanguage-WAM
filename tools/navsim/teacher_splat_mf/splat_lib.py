# 신규(2026-12-01): T3 — 교사 물체 Gaussian splat · 학생 검출 splat · 융합 특징 (docs/teacher_linked_splat_meanflow_20261201.md §1 T3, §2.3).
"""겹침 o = exp(−½ dᵀ(Σ_o + Σ_e)⁻¹ d). 시각 t = 0.5…4 s (8). 자차 = 후보 자세의 상자 중심 Gaussian.
teacher_occ(poses, obj) → T (B,16,8), Tttc (B,16,8)      (교사 답 obj: teacher_answers.py 규약, ego 좌표)
student_occ(poses, z, sl) → S (B,16,8)                   (에이전트 덤프 modes.npz, agfeat 와 같은 좌표 변환)
features(T, Tttc, S) → (B,16,NF) 11 개.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "epdms92_lang"))
sys.path.insert(0, os.path.join(HERE, "..", "epdms91"))
import langfeat as LF  # noqa: E402
import agfeat as AG  # noqa: E402

EGO_L, EGO_W, EGO_FWD = 5.176, 2.297, 1.461
TS = 0.5 * np.arange(1, 9)
S0, SK = 0.25, 0.5
NAMES = ["sp_T_max", "sp_T_sum", "sp_T_max1p5", "sp_Tttc_max", "sp_S_max", "sp_S_sum", "sp_S_max1p5",
         "sp_F_max", "sp_F_sum", "sp_Dplus", "sp_Dminus"]
NF = len(NAMES)
TEACHER_COLS = [0, 1, 2, 3, 7, 8, 9, 10]
STUDENT_COLS = [4, 5, 6]


def cov(h, a, b, s):
    """방위 h, 반축 분산 a², b², 등방 추가 s² → (…,2,2) 원소 (xx, xy, yy)."""
    c, sn = np.cos(h), np.sin(h)
    xx = c * c * a + sn * sn * b + s
    yy = sn * sn * a + c * c * b + s
    xy = c * sn * (a - b)
    return xx, xy, yy


def ego_gauss(poses):
    px, py, ph = poses[..., 0], poses[..., 1], poses[..., 2]
    cx = px + np.cos(ph) * EGO_FWD; cy = py + np.sin(ph) * EGO_FWD
    return cx, cy, cov(ph, (EGO_L / 2) ** 2, (EGO_W / 2) ** 2, 0.0)


def overlap(dx, dy, xx, xy, yy):
    det = xx * yy - xy * xy
    q = (yy * dx * dx - 2 * xy * dx * dy + xx * dy * dy) / det
    return np.exp(-0.5 * q)


def teacher_occ(poses, obj):
    B = len(poses)
    trk = LF.obj_tracks(obj)[:, :, 1:]                                   # (B,8o,8t,2)
    valid = obj[..., 0] > 0
    L, W, hd = obj[..., 4], obj[..., 5], obj[..., 6]
    has_h = np.isfinite(hd); h0 = np.where(has_h, hd, 0.0)
    a = np.where(has_h, (L / 2) ** 2, (W / 2) ** 2); b = (W / 2) ** 2
    mot = obj[..., 7]
    s = np.where((mot == 0)[..., None], S0, S0 + SK * TS[None, None]) ** 2          # (B,8o,8t)
    oxx, oxy, oyy = cov(h0[..., None], a[..., None], b[..., None], s)                  # (B,8o,8t)
    ex, ey, (exx, exy, eyy) = ego_gauss(poses)                                          # (B,16,8t)
    dx = trk[:, None, ..., 0] - ex[:, :, None]; dy = trk[:, None, ..., 1] - ey[:, :, None]   # (B,16,8o,8t)
    o = overlap(dx, dy, oxx[:, None] + exx[:, :, None], oxy[:, None] + exy[:, :, None], oyy[:, None] + eyy[:, :, None])
    o = np.where(valid[:, None, :, None], o, 0.0)
    T = 1 - np.prod(1 - o, 2)
    ttc = (obj[..., 15] <= 1) & valid
    Tttc = 1 - np.prod(1 - np.where(ttc[:, None, :, None], o, 0.0), 2)
    return T, Tttc


def student_occ(poses, z, sl):
    sc = z["ag_scores"][sl]; valid0 = sc >= AG.THR
    B = len(sc)
    Kw = max(int(valid0.sum(1).max()), 1)
    o_ = np.argsort(~valid0, 1, kind="stable")[:, :Kw]
    g = lambda X: np.take_along_axis(X, o_.reshape(o_.shape + (1,) * (X.ndim - 2)), 1)
    valid = g(valid0); scv = g(sc).astype(np.float64)
    box = g(z["ag_boxes"][sl].astype(np.float64))
    tj = g(z["ag_trajs"][sl].astype(np.float64))[..., :8, :]
    tsc = g(z["ag_traj_scores"][sl].astype(np.float64))
    l2e = z["lidar2ego"][sl].astype(np.float64)
    ctr = AG.to_ego(l2e, box[..., :2]); tj = AG.to_ego(l2e, tj)
    yaw0 = box[..., 6] + np.arctan2(l2e[:, 1, 0], l2e[:, 0, 0])[:, None]
    vel = AG.to_ego(l2e, box[..., 7:9]) - AG.to_ego(l2e, np.zeros_like(box[..., 7:9]))
    L = np.maximum(box[..., 3], 0.1); W = np.maximum(box[..., 4], 0.1)
    full = np.concatenate([np.broadcast_to(ctr[:, :, None, None], tj.shape[:3] + (1, 2)), tj], 3)
    hd = AG.headings(full, yaw0)[..., 1:]                                               # (B,K,6,8)
    mov = np.hypot(vel[..., 0], vel[..., 1]) > 0.5
    s = np.where(mov[..., None], S0 + SK * TS[None, None], S0) ** 2                     # (B,K,8)
    axx, axy, ayy = cov(hd, ((L / 2) ** 2)[..., None, None], ((W / 2) ** 2)[..., None, None], s[:, :, None])   # (B,K,6,8)
    pm = tsc / np.maximum(tsc.sum(-1, keepdims=True), 1e-9)
    w = np.where(valid[..., None], scv[..., None] * pm, 0.0)                             # (B,K,6)
    ex, ey, (exx, exy, eyy) = ego_gauss(poses)                                           # (B,16,8)
    E = lambda v: v[:, :, None, None]                                                    # (B,16,1,1,8)
    dx = tj[:, None, ..., 0] - E(ex); dy = tj[:, None, ..., 1] - E(ey)                  # (B,16,K,6,8)
    o = overlap(dx, dy, axx[:, None] + E(exx), axy[:, None] + E(exy), ayy[:, None] + E(eyy))
    occ = np.minimum(1.0, (o * w[:, None, :, :, None]).sum(3))                           # (B,16,K,8)
    return 1 - np.prod(1 - occ, 2)


def features(T, Tttc, S):
    F_ = 1 - (1 - T) * (1 - S)
    f = [T.max(-1), T.mean(-1), T[..., :3].max(-1), Tttc.max(-1), S.max(-1), S.mean(-1), S[..., :3].max(-1),
         F_.max(-1), F_.mean(-1), (T - S).max(-1), (S - T).max(-1)]
    out = np.stack(f, -1)
    if not np.isfinite(out).all():
        raise RuntimeError("비유한 splat 특징")
    return out


def student_dir(dd, chunk=32):
    """에이전트 덤프 폴더 → <dd>/../splat_<이름>.npz 아님: 결과 배열을 돌려줌 (tokens, S (n,16,8))."""
    z = np.load(os.path.join(dd, "modes.npz"))
    n = len(z["tokens"]); poses = z["poses16"].astype(np.float64)
    S = np.zeros((n, 16, 8), np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        S[sl] = student_occ(poses[sl], z, sl)
    if not np.isfinite(S).all():
        raise RuntimeError(f"{dd}: 비유한 학생 점유")
    return z["tokens"], S
