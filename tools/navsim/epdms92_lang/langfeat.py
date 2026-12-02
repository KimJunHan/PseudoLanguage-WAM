# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 언어 경로 — 교사 답(teacher_answers.py 산출) × 후보 궤적 기하 특징 (docs/navsim_epdms92_lang_20261130.md §0.2).
"""lang_features(d, ans_idx, A) → (n,16,NF). d = stage2_lib.load 결과(poses (n,16,8,3) ego, ego (n,7)), A = teacher_answers npz,
ans_idx (n,) = 각 token 이 쓸 답의 행 번호(실제 = 자기 token, 섞기 대조 = shuffle_index).
"""
import numpy as np

EGO_L, EGO_W, EGO_FWD = 5.176, 2.297, 1.461
XA, XB, HW = EGO_FWD - EGO_L / 2, EGO_FWD + EGO_L / 2, EGO_W / 2
CAP_OBJ, CAP_MAP = 10.0, 15.0
NAMES = (["obj_cmin", "obj_cmin_1p5", "obj_tmin", "obj_nclose", "obj_cmin_ttcflag", "obj_cmin_moving", "obj_cmin_vru",
          "sc_nobj", "sc_nlt2", "sc_n24", "sc_nmoving",
          "map_bnd_margin", "map_div_margin", "map_div_cross", "map_free_excess", "sc_pc_dist", "sc_ndiv", "sc_nbnd"] +
         [f"lon_{k}" for k in range(4)] + [f"lat_{k}" for k in range(5)] + ["v_end", "dv_end",
          "act_ade", "act_fde", "act_dx", "act_dy", "act_ade_rank", "sc_act_len"])
NF = len(NAMES)
TS = 0.5 * np.arange(1, 9)


def _pt_rect(px, py, xa, xb, hw):
    dx = np.maximum(np.maximum(xa - px, 0.0), px - xb)
    dy = np.maximum(np.abs(py) - hw, 0.0)
    return np.hypot(dx, dy)


def obj_tracks(obj):
    """obj (B,8,F) → 위치 (B,8,9,2)(t = 0, 0.5, …, 4 s). 미래 nan 은 직전 매듭 값으로 채움, 3→4 s 는 마지막 구간 외삽."""
    B = len(obj)
    knots = np.zeros((B, 8, 4, 2))
    knots[:, :, 0] = obj[..., 2:4]
    for j in range(3):
        f = obj[..., 9 + 2 * j:11 + 2 * j]
        prev = knots[:, :, j]
        cand = obj[..., 2:4] + f
        knots[:, :, j + 1] = np.where(np.isnan(f), prev, cand)
    t = 0.5 * np.arange(9)
    out = np.empty((B, 8, 9, 2))
    for k, tt in enumerate(t):
        if tt <= 3:
            j = min(int(tt), 2); w = tt - j
            out[:, :, k] = knots[:, :, j] * (1 - w) + knots[:, :, j + 1] * w
        else:
            out[:, :, k] = knots[:, :, 3] + (knots[:, :, 3] - knots[:, :, 2]) * (tt - 3)
    return out


def obj_clearance(poses, obj):
    """poses (B,16,8,3), obj (B,8,F) → 여유거리 (B,16,8obj,8t) (없는 물체 = inf)."""
    trk = obj_tracks(obj)[:, :, 1:]                                   # (B,8,8t,2)
    valid = obj[..., 0] > 0
    L, W, hd = obj[..., 4], obj[..., 5], obj[..., 6]
    has_h = np.isfinite(hd)
    hd0 = np.where(has_h, hd, 0.0)
    # 물체 모서리(물체 프레임) → ego 프레임 오프셋 (B,8,5,2): 4 모서리 + 중심
    sx = np.array([0.5, 0.5, -0.5, -0.5, 0.0]); sy = np.array([0.5, -0.5, 0.5, -0.5, 0.0])
    lx = L[..., None] * sx; ly = W[..., None] * sy
    c, s = np.cos(hd0)[..., None], np.sin(hd0)[..., None]
    off = np.stack([c * lx - s * ly, s * lx + c * ly], -1)
    off = np.where(has_h[..., None, None], off, 0.0)                  # 방위 미상 → 중심만(원 반경으로 뺌)
    rad = np.where(has_h, 0.0, W / 2)
    P = trk[:, :, :, None, :] + off[:, :, None, :, :]                 # (B,8o,8t,5,2)
    px, py, ph = poses[..., 0], poses[..., 1], poses[..., 2]          # (B,16,8t)
    # 물체 점 → 후보 자세 프레임
    dxw = P[:, None, ..., 0] - px[:, :, None, :, None]               # (B,16,8o,8t,5)
    dyw = P[:, None, ..., 1] - py[:, :, None, :, None]
    cp, sp = np.cos(ph)[:, :, None, :, None], np.sin(ph)[:, :, None, :, None]
    rx = cp * dxw + sp * dyw; ry = -sp * dxw + cp * dyw
    d1 = _pt_rect(rx, ry, XA, XB, HW).min(-1)                         # (B,16,8o,8t)
    # 자차 모서리 → 물체 프레임 (방위 있는 물체만)
    ex = np.array([XA, XA, XB, XB]); ey = np.array([HW, -HW, HW, -HW])
    cph, sph = np.cos(ph)[..., None], np.sin(ph)[..., None]
    EX = px[..., None] + cph * ex - sph * ey; EY = py[..., None] + sph * ex + cph * ey     # (B,16,8t,4)
    ox, oy = trk[..., 0], trk[..., 1]                                 # (B,8o,8t)
    qx = EX[:, :, None] - ox[:, None, :, :, None]; qy = EY[:, :, None] - oy[:, None, :, :, None]   # (B,16,8o,8t,4)
    co, so = np.cos(hd0)[:, None, :, None, None], np.sin(hd0)[:, None, :, None, None]
    ux = co * qx + so * qy; uy = -so * qx + co * qy
    d2 = _pt_rect(ux, uy, -L[:, None, :, None, None] / 2, L[:, None, :, None, None] / 2, W[:, None, :, None, None] / 2).min(-1)
    d2 = np.where(has_h[:, None, :, None], d2, np.inf)
    dist = np.maximum(np.minimum(d1, d2) - rad[:, None, :, None], 0.0)
    return np.where(valid[:, None, :, None], dist, np.inf)


def section_y(poses, X):
    """후보가 전방 X m 단면을 처음 지날 때의 횡 위치 (B,16) (못 닿으면 nan). 원점 (0,0) 포함."""
    x = np.concatenate([np.zeros(poses.shape[:2] + (1,)), poses[..., 0]], -1)
    y = np.concatenate([np.zeros(poses.shape[:2] + (1,)), poses[..., 1]], -1)
    if X == 0:
        return np.zeros(poses.shape[:2])
    a, b = x[..., :-1] - X, x[..., 1:] - X
    cross = (a <= 0) & (b >= 0) & (x[..., 1:] != x[..., :-1])
    any_ = cross.any(-1)
    k = np.argmax(cross, -1)
    xa_ = np.take_along_axis(x[..., :-1], k[..., None], -1)[..., 0]; xb_ = np.take_along_axis(x[..., 1:], k[..., None], -1)[..., 0]
    ya_ = np.take_along_axis(y[..., :-1], k[..., None], -1)[..., 0]; yb_ = np.take_along_axis(y[..., 1:], k[..., None], -1)[..., 0]
    w = (X - xa_) / np.where(xb_ != xa_, xb_ - xa_, 1.0)
    return np.where(any_, ya_ + w * (yb_ - ya_), np.nan)


def lang_features(d, ans_idx, A, chunk=1500):
    n = len(d["tokens"])
    out = np.zeros((n, 16, NF), np.float32)
    v0 = np.hypot(d["ego"][:, 3], d["ego"][:, 4])
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk)); ai = ans_idx[sl]
        poses = d["poses"][sl]; B = len(poses)
        obj = A["obj"][ai]; mp = A["mp"][ai]; act = A["act"][ai]
        F = []
        # ---- 물체
        cl = obj_clearance(poses, obj)                                # (B,16,8o,8t)
        cap = lambda v: np.minimum(v, CAP_OBJ)
        cmin_t = cl.min(2)                                            # (B,16,8t)
        F += [cap(cmin_t.min(-1)), cap(cmin_t[..., :3].min(-1)), (np.argmin(cmin_t, -1) + 1) * 0.5 / 4.0,
              (cl.min(-1) < 0.5).sum(-1).astype(float)]
        ttc = obj[..., 15]; mot = obj[..., 7]; cls = obj[..., 1]
        for m in ((ttc <= 1), (mot == 1), np.isin(cls, (1, 2))):
            F.append(cap(np.where(m[:, None, :, None], cl, np.inf).min((-1, -2))))
        rep = lambda v: np.repeat(np.asarray(v, float)[:, None], 16, 1)
        val = obj[..., 0] > 0
        F += [rep(val.sum(1)), rep((val & (ttc == 0)).sum(1)), rep((val & (ttc == 1)).sum(1)), rep((val & (mot == 1)).sum(1))]
        # ---- 지도
        bm, dm, dx_ = [], [], np.zeros((B, 16))
        for j, X in enumerate((0, 10, 20)):
            yc = section_y(poses, X)
            div_l, div_r, bnd_l, bnd_r = [mp[:, 4 + 4 * j + q][:, None] for q in range(4)]
            bm.append(np.fmin(bnd_l - yc, bnd_r + yc) - HW)
            dm.append(np.fmin(div_l - yc, div_r + yc) - HW)
            dx_ += ((yc > div_l) | (yc < -div_r)).astype(float)       # nan 비교는 False
        bm = np.stack(bm, -1); dm = np.stack(dm, -1)
        F += [np.where(np.isnan(bm).all(-1), CAP_MAP, np.nanmin(np.where(np.isnan(bm), np.inf, bm), -1)).clip(-CAP_MAP, CAP_MAP),
              np.where(np.isnan(dm).all(-1), CAP_MAP, np.nanmin(np.where(np.isnan(dm), np.inf, dm), -1)).clip(-CAP_MAP, CAP_MAP), dx_]
        xr = np.where(np.abs(poses[..., 1]) < 1.5, poses[..., 0], 0.0).max(-1)
        F += [xr - mp[:, 16][:, None], rep(mp[:, 1]), rep(mp[:, 2]), rep(mp[:, 3])]
        # ---- 의도
        lon = A["lon"][ai]; lat = A["lat"][ai]
        F += [rep(lon == k) for k in range(4)] + [rep(lat == k) for k in range(5)]
        ve = np.hypot(*(poses[:, :, 7, :2] - poses[:, :, 6, :2]).transpose(2, 0, 1)) / 0.5
        F += [ve, ve - v0[sl][:, None]]
        # ---- 행동 궤적
        diff = np.linalg.norm(poses[..., :2] - act[:, None], axis=-1)   # (B,16,8)
        ade = diff.mean(-1)
        F += [ade, diff[..., -1], poses[:, :, 7, 0] - act[:, None, 7, 0], poses[:, :, 7, 1] - act[:, None, 7, 1],
              np.argsort(np.argsort(ade, 1), 1) / 15.0,
              rep(np.linalg.norm(np.diff(np.concatenate([np.zeros((B, 1, 2)), act], 1), axis=1), axis=-1).sum(-1))]
        blk = np.stack([np.asarray(f, float) for f in F], -1)
        assert blk.shape == (B, 16, NF), blk.shape
        if not np.isfinite(blk).all():
            bad = np.where(~np.isfinite(blk))
            raise RuntimeError(f"비유한 언어 특징: 열 {sorted(set(NAMES[k] for k in bad[2]))}")
        out[sl] = blk
    return out


def own_index(d, A):
    pos = {t: i for i, t in enumerate(A["tokens"].astype(str))}
    return np.array([pos[t] for t in d["tokens"]])


def shuffle_index(d, A, seed=0):
    """로그 단위 고정점 없는 순열: token i → 다른 로그의 (로그 안 위치 mod 길이) token 의 답 행."""
    own = own_index(d, A)
    logs = np.unique(d["log"])
    order = np.random.default_rng(seed).permutation(len(logs))
    target = {logs[order[k]]: logs[order[(k + 1) % len(logs)]] for k in range(len(logs))}
    rows = {lg: np.where(d["log"] == lg)[0] for lg in logs}
    out = np.empty(len(own), int)
    for lg in logs:
        src, dst = rows[lg], rows[target[lg]]
        assert target[lg] != lg
        out[src] = own[dst[np.arange(len(src)) % len(dst)]]
    return out
