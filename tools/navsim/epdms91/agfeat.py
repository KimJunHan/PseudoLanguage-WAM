# 신규(2026-11-30): NAVSIM EPDMS ≥ 91 — 모델 자체 예측 에이전트(검출 상자 + 운동 예측 6 모드) × 후보 궤적 기하 특징 (docs/navsim_epdms91_20261130.md §0.3).
"""덤프 폴더(dump_*_agent.py 산출 modes.npz: poses16 (n,16,8,3) ego, ag_boxes (n,64,10) 라이다 [x,y,z,l,w,h,yaw,vx,vy,vz],
ag_scores, ag_labels, ag_trajs (n,64,6,12,2) 라이다 절대 위치(0.5 s 걸음), ag_traj_scores (n,64,6) sigmoid, lidar2ego)
→ <dir>/agfeat.npz (tokens, af (n,16,NF) float32).
상자 규약(스모크에서 확인): 3 번 = 진행 방향 길이(차량 평균 4.8), 4 번 = 폭, yaw = 속도 방향과 일치. 궤적 = decoder 의 cumsum + 상자 중심(절대 위치).
사용: python tools/navsim/epdms91/agfeat.py <dump_dir> [<dump_dir> ...]
"""
import os
import sys
import time

import numpy as np

THR = 0.3
CAP = 10.0
EGO_L, EGO_W, EGO_FWD = 5.176, 2.297, 1.461            # langfeat.py 와 같은 치수(후축 기준)
XA, XB, HW = EGO_FWD - EGO_L / 2, EGO_FWD + EGO_L / 2, EGO_W / 2
NT = 8                                                  # 후보 0.5–4 s
NAMES = ["ag_cmin_top1", "ag_cmin_top1_1p5", "ag_tmin", "ag_nclose", "ag_cmin_any", "ag_pcoll", "ag_cmin_static",
         "ag_cmin_moving", "ag_cmin_vru", "ag_tcontact", "sc_nag", "sc_nag20", "sc_nmoving"]
NF = len(NAMES)


def _pt_rect(px, py, xa, xb, hw):
    dx = np.maximum(np.maximum(xa - px, 0.0), px - xb)
    dy = np.maximum(np.abs(py) - hw, 0.0)
    return np.hypot(dx, dy)


def to_ego(l2e, xy):
    """l2e (B,4,4), xy (B,...,2) → ego (B,...,2)."""
    R = l2e[:, :2, :2]; t = l2e[:, :2, 3]
    sh = xy.shape
    f = xy.reshape(sh[0], -1, 2)
    return (np.einsum("bij,bnj->bni", R, f) + t[:, None]).reshape(sh)


def headings(pos, yaw0):
    """pos (B,K,M,T,2) 절대 위치, yaw0 (B,K) → 방위 (B,K,M,T): 직전 위치(처음은 상자 중심은 호출자가 붙임)에서의 이동 방향, 이동 < 0.2 m 면 직전 방위."""
    B, K, M, T, _ = pos.shape
    out = np.empty((B, K, M, T))
    prev = np.broadcast_to(yaw0[:, :, None], (B, K, M)).copy()
    for t in range(1, T):
        dv = pos[:, :, :, t] - pos[:, :, :, t - 1]
        mv = np.hypot(dv[..., 0], dv[..., 1]) >= 0.2
        prev = np.where(mv, np.arctan2(dv[..., 1], dv[..., 0]), prev)
        out[:, :, :, t] = prev
    out[:, :, :, 0] = out[:, :, :, 1] if T > 1 else yaw0[:, :, None]
    return out


def clearance(poses, apos, ahd, L, W):
    """poses (B,16,T,3) ego, apos (B,K,M,T,2), ahd (B,K,M,T), L/W (B,K) → 여유 (B,16,K,M,T) (사각형-사각형, 겹치면 0)."""
    px, py, ph = poses[..., 0], poses[..., 1], poses[..., 2]                       # (B,16,T)
    sx = np.array([0.5, 0.5, -0.5, -0.5, 0.0]); sy = np.array([0.5, -0.5, 0.5, -0.5, 0.0])
    Lb, Wb = L[:, :, None, None, None], W[:, :, None, None, None]
    c, s = np.cos(ahd)[..., None], np.sin(ahd)[..., None]
    ox = apos[..., 0][..., None] + c * (Lb * sx) - s * (Wb * sy)                    # (B,K,M,T,5)
    oy = apos[..., 1][..., None] + s * (Lb * sx) + c * (Wb * sy)
    P = lambda a: a[:, None]                                                         # → (B,1,K,M,T,5)
    E = lambda a: a[:, :, None, None, :, None]                                       # (B,16,T) → (B,16,1,1,T,1)
    dx = P(ox) - E(px); dy = P(oy) - E(py)
    cp, sp = np.cos(E(ph)), np.sin(E(ph))
    d1 = _pt_rect(cp * dx + sp * dy, -sp * dx + cp * dy, XA, XB, HW).min(-1)       # (B,16,K,M,T)
    ex = np.array([XA, XA, XB, XB]); ey = np.array([HW, -HW, HW, -HW])
    cph, sph = np.cos(ph)[..., None], np.sin(ph)[..., None]
    EX = px[..., None] + cph * ex - sph * ey; EY = py[..., None] + sph * ex + cph * ey   # (B,16,T,4)
    qx = EX[:, :, None, None] - apos[..., 0][:, None, ..., None]                    # (B,16,K,M,T,4)
    qy = EY[:, :, None, None] - apos[..., 1][:, None, ..., None]
    co, so = np.cos(ahd)[:, None, ..., None], np.sin(ahd)[:, None, ..., None]
    ux = co * qx + so * qy; uy = -so * qx + co * qy
    Lh = L[:, None, :, None, None, None] / 2; Wh = W[:, None, :, None, None, None] / 2
    d2 = _pt_rect(ux, uy, -Lh, Lh, Wh).min(-1)
    return np.minimum(d1, d2)


def features_block(poses, z, sl):
    """poses (B,16,8,3) ego; z = modes.npz; sl = 행 slice → (B,16,NF)."""
    sc = z["ag_scores"][sl]; valid0 = sc >= THR
    B = len(sc)
    Kw = max(int(valid0.sum(1).max()), 1)
    o = np.argsort(~valid0, 1, kind="stable")[:, :Kw]                                # 유효 에이전트를 앞으로(점수 순 유지)
    g = lambda X: np.take_along_axis(X, o.reshape(o.shape + (1,) * (X.ndim - 2)), 1)
    valid = g(valid0)
    box = g(z["ag_boxes"][sl].astype(np.float64)); lab = g(z["ag_labels"][sl])
    tj = g(z["ag_trajs"][sl].astype(np.float64))[..., :NT, :]                        # (B,K,6,8,2)
    tsc = g(z["ag_traj_scores"][sl].astype(np.float64))                              # (B,K,6)
    l2e = z["lidar2ego"][sl].astype(np.float64)
    ctr = to_ego(l2e, box[..., :2])                                                  # (B,K,2)
    tj = to_ego(l2e, tj)
    yaw_off = np.arctan2(l2e[:, 1, 0], l2e[:, 0, 0])[:, None]
    yaw0 = box[..., 6] + yaw_off
    vel = to_ego(l2e, box[..., 7:9]) - to_ego(l2e, np.zeros_like(box[..., 7:9]))
    L = np.maximum(box[..., 3], 0.1); W = np.maximum(box[..., 4], 0.1)
    full = np.concatenate([np.broadcast_to(ctr[:, :, None, None], tj.shape[:3] + (1, 2)), tj], 3)   # (B,K,6,9,2) t=0..4 s
    hd = headings(full, yaw0)[..., 1:]
    cl = clearance(poses, tj, hd, L, W)                                              # (B,16,K,6,8)
    cl = np.where(valid[:, None, :, None, None], cl, np.inf)
    top = tsc.argmax(-1)                                                             # (B,K)
    clt = np.take_along_axis(cl, top[:, None, :, None, None], 3)[:, :, :, 0]         # (B,16,K,8)
    cap = lambda v: np.minimum(v, CAP)
    mt = clt.min(2)                                                                  # (B,16,8)
    F = [cap(mt.min(-1)), cap(mt[..., :3].min(-1)), (np.argmin(mt, -1) + 1) * 0.5 / 4.0,
         (clt.min(-1) < 0.5).sum(-1).astype(float), cap(cl.min((2, 3, 4)))]
    pm = tsc / np.maximum(tsc.sum(-1, keepdims=True), 1e-9)                          # (B,K,6)
    hit = (cl.min(-1) < 0.3).astype(float)                                           # (B,16,K,6)
    F.append((hit * pm[:, None]).sum(-1).max(-1) if Kw else np.zeros((B, 16)))
    stat = np.broadcast_to(ctr[:, :, None, None], (B, Kw, 1, NT, 2))
    cls_ = clearance(poses, stat, np.broadcast_to(yaw0[:, :, None, None], (B, Kw, 1, NT)), L, W)[:, :, :, 0]
    F.append(cap(np.where(valid[:, None, :, None], cls_, np.inf).min((2, 3))))
    spd = np.hypot(vel[..., 0], vel[..., 1])
    for m in (spd > 0.5, np.isin(lab, (1, 2))):
        F.append(cap(np.where(m[:, None, :, None], clt, np.inf).min((2, 3))))
    hitt = mt < 0.3
    F.append(np.where(hitt.any(-1), (np.argmax(hitt, -1) + 1) * 0.5, 5.0) / 4.0)
    rep = lambda v: np.repeat(np.asarray(v, float)[:, None], 16, 1)
    F += [rep(valid.sum(1)), rep((valid & (np.hypot(ctr[..., 0], ctr[..., 1]) < 20)).sum(1)), rep((valid & (spd > 0.5)).sum(1))]
    blk = np.stack([np.asarray(f, float) for f in F], -1)
    assert blk.shape == (B, 16, NF), blk.shape
    if not np.isfinite(blk).all():
        bad = np.where(~np.isfinite(blk))
        raise RuntimeError(f"비유한 에이전트 특징: 열 {sorted(set(NAMES[k] for k in bad[2]))}")
    return blk


def compute_dir(dd, chunk=64):
    z = np.load(os.path.join(dd, "modes.npz"))
    for k in ("ag_boxes", "ag_scores", "ag_labels", "ag_trajs", "ag_traj_scores", "lidar2ego", "poses16"):
        if k not in z.files:
            raise RuntimeError(f"{dd}: 키 {k} 없음")
    n = len(z["tokens"]); poses = z["poses16"].astype(np.float64)
    out = np.zeros((n, 16, NF), np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        out[sl] = features_block(poses[sl], z, sl)
    np.savez(os.path.join(dd, "agfeat.npz"), tokens=z["tokens"], af=out, names=np.array(NAMES))
    return out


if __name__ == "__main__":
    for dd in sys.argv[1:]:
        t0 = time.time()
        af = compute_dir(dd)
        print(f"[agfeat] {dd}: {af.shape} {time.time() - t0:.0f}s", flush=True)
