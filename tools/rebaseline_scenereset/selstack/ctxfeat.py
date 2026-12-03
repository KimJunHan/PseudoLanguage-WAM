# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02 18:4x): 데이터셋 공통 선택 스택 — 지도(mf)·교사 답(lf) 묶음의 K·T·자차 상자 일반화판(사용자 18:2x: nuScenes 특징 묶음 = NAVSIM).
"""tools/navsim/epdms92/mapfeat92.features_chunk 와 tools/navsim/epdms92_lang/langfeat.lang_features 의 일반화판.
바뀐 것은 상수만: 후보 수 K, 시점 수 T(간격 0.5 s), 자차 상자 rect=(XA, XB, HW)(후보 원점 기준). 연산 순서는 원본 그대로이므로
K = 16·T = 8·NAVSIM 자차 상자에서 원본과 비트 동일해야 한다(tools/selstack/parity_ctxfeat.py 가 단언).
T 에 따라 바뀌는 정의: '끝 2 s' = 마지막 4 점, '끝점' = 점 T−1, 물체 궤적 매듭 시각 0.5·(0..T), 행동 궤적 길이 T, 끝 속도 = (점 T−1 − 점 T−2)/0.5,
ADE 순위 정규화 /(K−1).
"""
import numpy as np

# ---------------------------------------------------------------- 지도(mapfeat92 일반화)
MAP_THR, MAP_CAP = 0.3, 30.0
MAP_NAMES = ["bnd_min", "bnd_min_2s", "bnd_cross", "div_mean", "div_max", "ang_mean", "ang_max", "ped_min", "n_bnd", "n_div", "bnd_min_end"]
MF = len(MAP_NAMES)


def _seg_dist(P, A, B, M):
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(-1), 1e-9)
    AP = P[:, :, None, :] - A[:, None]
    t = np.clip((AP * AB[:, None]).sum(-1) / L2[:, None], 0, 1)
    D = np.linalg.norm(AP - t[..., None] * AB[:, None], axis=-1)
    D = np.where(M[:, None], D, np.inf)
    j = D.argmin(-1)
    return np.take_along_axis(D, j[..., None], -1)[..., 0], j


def _cross_count(P0, P1, A, B, M):
    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
    p0, p1 = P0[:, :, None], P1[:, :, None]
    a, b = A[:, None], B[:, None]
    o1, o2 = orient(p0, p1, a), orient(p0, p1, b)
    o3, o4 = orient(a, b, p0), orient(a, b, p1)
    X = (o1 * o2 < 0) & (o3 * o4 < 0) & M[:, None]
    return X.sum(-1)


def _compact(A, B, M):
    w = max(int(M.sum(1).max()), 1)
    o = np.argsort(~M, 1, kind="stable")[:, :w]
    g = lambda X: np.take_along_axis(X, o[..., None].repeat(2, -1), 1)  # noqa: E731
    return g(A), g(B), np.take_along_axis(M, o, 1)


def map_chunk(modes, mp, ms, ml, l2e):
    """modes (b,K,T,2) 후보 좌표, mp (b,E,P,2) 예측 지도 꺾은선(같은 원 좌표), ms (b,E) 점수, ml (b,E) 클래스(0 ped·1 div·2 bnd),
    l2e (b,4,4) 원 좌표 → 스택 좌표(x 전진) 변환 → (b,K,MF)."""
    b, K, T = modes.shape[:3]
    E, Pn = mp.shape[1], mp.shape[2]
    R, t = l2e[:, :2, :2].astype(np.float32), l2e[:, :2, 3].astype(np.float32)
    tr = np.einsum("bij,bkpj->bkpi", R, modes.astype(np.float32)) + t[:, None, None]
    pts = np.einsum("bij,bepj->bepi", R, mp.astype(np.float32)) + t[:, None, None]
    A, Bp = pts[:, :, :-1], pts[:, :, 1:]
    valid = (ms >= MAP_THR)
    A = A.reshape(b, -1, 2); Bp = Bp.reshape(b, -1, 2)
    cls = np.repeat(ml, Pn - 1, 1); vv = np.repeat(valid, Pn - 1, 1)
    Mb, Md, Mp = vv & (cls == 2), vv & (cls == 1), vv & (cls == 0)
    P = tr.reshape(b, K * T, 2)
    out = np.zeros((b, K, MF))
    Ab, Bb, Mb = _compact(A, Bp, Mb); Ad, Bd, Md = _compact(A, Bp, Md); Ap, Bpp, Mp = _compact(A, Bp, Mp)
    db, _ = _seg_dist(P, Ab, Bb, Mb); db = np.minimum(db, MAP_CAP).reshape(b, K, T)
    out[..., 0] = db.min(-1); out[..., 1] = db[..., T - 4:].min(-1); out[..., 10] = db[..., T - 1]
    P0 = np.concatenate([np.repeat(t[:, None, None], K, 1), tr[:, :, :-1]], 2).reshape(b, K * T, 2)
    out[..., 2] = _cross_count(P0, P, Ab, Bb, Mb).reshape(b, K, T).sum(-1)
    dd, jd = _seg_dist(P, Ad, Bd, Md)
    has_d = Md.any(1)
    dd = np.minimum(dd, MAP_CAP).reshape(b, K, T)
    out[..., 3] = dd.mean(-1); out[..., 4] = dd.max(-1)
    seg = (np.take_along_axis(Bd, jd.reshape(b, K * T, 1).repeat(2, -1), 1) - np.take_along_axis(Ad, jd.reshape(b, K * T, 1).repeat(2, -1), 1))
    mv = (P - P0)
    nm, ns = np.linalg.norm(mv, axis=-1), np.linalg.norm(seg, axis=-1)
    cosv = np.abs((mv * seg).sum(-1)) / np.maximum(nm * ns, 1e-9)
    ang = np.arccos(np.clip(cosv, 0, 1))
    ang = np.where((nm > 0.1) & has_d[:, None], ang, 0.0).reshape(b, K, T)
    out[..., 5] = ang.mean(-1); out[..., 6] = ang.max(-1)
    dp, _ = _seg_dist(P, Ap, Bpp, Mp); out[..., 7] = np.minimum(dp, MAP_CAP).reshape(b, K, T).min(-1)
    out[..., 8] = (valid & (ml == 2)).sum(1)[:, None]; out[..., 9] = (valid & (ml == 1)).sum(1)[:, None]
    assert np.isfinite(out).all()
    return out.astype(np.float32)


def map_block(modes, mp, ms, ml, l2e, chunk=150):
    n = len(modes)
    out = np.zeros((n, modes.shape[1], MF), np.float32)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out[s:e] = map_chunk(modes[s:e], mp[s:e], ms[s:e], ml[s:e], l2e[s:e])
    return out


# ---------------------------------------------------------------- 교사 답(langfeat 일반화)
CAP_OBJ, CAP_MAP = 10.0, 15.0
LANG_NAMES = (["obj_cmin", "obj_cmin_1p5", "obj_tmin", "obj_nclose", "obj_cmin_ttcflag", "obj_cmin_moving", "obj_cmin_vru",
               "sc_nobj", "sc_nlt2", "sc_n24", "sc_nmoving",
               "map_bnd_margin", "map_div_margin", "map_div_cross", "map_free_excess", "sc_pc_dist", "sc_ndiv", "sc_nbnd"] +
              [f"lon_{k}" for k in range(4)] + [f"lat_{k}" for k in range(5)] + ["v_end", "dv_end",
               "act_ade", "act_fde", "act_dx", "act_dy", "act_ade_rank", "sc_act_len"])
NF = len(LANG_NAMES)


def _pt_rect(px, py, xa, xb, hw):
    dx = np.maximum(np.maximum(xa - px, 0.0), px - xb)
    dy = np.maximum(np.abs(py) - hw, 0.0)
    return np.hypot(dx, dy)


def obj_tracks(obj, T):
    """obj (B,8,F) → 위치 (B,8,T+1,2)(t = 0, 0.5, …, 0.5·T). 미래 nan 은 직전 매듭 값, 3 s 너머는 마지막 구간 외삽."""
    B = len(obj)
    knots = np.zeros((B, 8, 4, 2))
    knots[:, :, 0] = obj[..., 2:4]
    for j in range(3):
        f = obj[..., 9 + 2 * j:11 + 2 * j]
        prev = knots[:, :, j]
        cand = obj[..., 2:4] + f
        knots[:, :, j + 1] = np.where(np.isnan(f), prev, cand)
    t = 0.5 * np.arange(T + 1)
    out = np.empty((B, 8, T + 1, 2))
    for k, tt in enumerate(t):
        if tt <= 3:
            j = min(int(tt), 2); w = tt - j
            out[:, :, k] = knots[:, :, j] * (1 - w) + knots[:, :, j + 1] * w
        else:
            out[:, :, k] = knots[:, :, 3] + (knots[:, :, 3] - knots[:, :, 2]) * (tt - 3)
    return out


def obj_clearance(poses, obj, rect):
    XA, XB, HW = rect
    T = poses.shape[2]
    trk = obj_tracks(obj, T)[:, :, 1:]
    valid = obj[..., 0] > 0
    L, W, hd = obj[..., 4], obj[..., 5], obj[..., 6]
    has_h = np.isfinite(hd)
    hd0 = np.where(has_h, hd, 0.0)
    sx = np.array([0.5, 0.5, -0.5, -0.5, 0.0]); sy = np.array([0.5, -0.5, 0.5, -0.5, 0.0])
    lx = L[..., None] * sx; ly = W[..., None] * sy
    c, s = np.cos(hd0)[..., None], np.sin(hd0)[..., None]
    off = np.stack([c * lx - s * ly, s * lx + c * ly], -1)
    off = np.where(has_h[..., None, None], off, 0.0)
    rad = np.where(has_h, 0.0, W / 2)
    P = trk[:, :, :, None, :] + off[:, :, None, :, :]
    px, py, ph = poses[..., 0], poses[..., 1], poses[..., 2]
    dxw = P[:, None, ..., 0] - px[:, :, None, :, None]
    dyw = P[:, None, ..., 1] - py[:, :, None, :, None]
    cp, sp = np.cos(ph)[:, :, None, :, None], np.sin(ph)[:, :, None, :, None]
    rx = cp * dxw + sp * dyw; ry = -sp * dxw + cp * dyw
    d1 = _pt_rect(rx, ry, XA, XB, HW).min(-1)
    ex = np.array([XA, XA, XB, XB]); ey = np.array([HW, -HW, HW, -HW])
    cph, sph = np.cos(ph)[..., None], np.sin(ph)[..., None]
    EX = px[..., None] + cph * ex - sph * ey; EY = py[..., None] + sph * ex + cph * ey
    ox, oy = trk[..., 0], trk[..., 1]
    qx = EX[:, :, None] - ox[:, None, :, :, None]; qy = EY[:, :, None] - oy[:, None, :, :, None]
    co, so = np.cos(hd0)[:, None, :, None, None], np.sin(hd0)[:, None, :, None, None]
    ux = co * qx + so * qy; uy = -so * qx + co * qy
    d2 = _pt_rect(ux, uy, -L[:, None, :, None, None] / 2, L[:, None, :, None, None] / 2, W[:, None, :, None, None] / 2).min(-1)
    d2 = np.where(has_h[:, None, :, None], d2, np.inf)
    dist = np.maximum(np.minimum(d1, d2) - rad[:, None, :, None], 0.0)
    return np.where(valid[:, None, :, None], dist, np.inf)


def section_y(poses, X):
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


def lang_block(poses_all, v0_all, A, ans_idx, rect, chunk=1500):
    """poses_all (n,K,T,3) 스택 좌표, v0_all (n,) 자차 속력, A 교사 답(obj·mp·lon·lat·act (·,T,2)), ans_idx (n,) 답 행 → (n,K,NF)."""
    XA, XB, HW = rect
    n, K, T = poses_all.shape[:3]
    out = np.zeros((n, K, NF), np.float32)
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk)); ai = ans_idx[sl]
        poses = poses_all[sl]; B = len(poses)
        obj = A["obj"][ai]; mp = A["mp"][ai]; act = A["act"][ai]
        if act.shape[1] != T:
            raise RuntimeError(f"교사 행동 길이 {act.shape[1]} ≠ T {T}")
        F = []
        cl = obj_clearance(poses, obj, rect)
        cap = lambda v: np.minimum(v, CAP_OBJ)  # noqa: E731
        cmin_t = cl.min(2)
        F += [cap(cmin_t.min(-1)), cap(cmin_t[..., :3].min(-1)), (np.argmin(cmin_t, -1) + 1) * 0.5 / 4.0,
              (cl.min(-1) < 0.5).sum(-1).astype(float)]
        ttc = obj[..., 15]; mot = obj[..., 7]; cls = obj[..., 1]
        for m in ((ttc <= 1), (mot == 1), np.isin(cls, (1, 2))):
            F.append(cap(np.where(m[:, None, :, None], cl, np.inf).min((-1, -2))))
        rep = lambda v: np.repeat(np.asarray(v, float)[:, None], K, 1)  # noqa: E731
        val = obj[..., 0] > 0
        F += [rep(val.sum(1)), rep((val & (ttc == 0)).sum(1)), rep((val & (ttc == 1)).sum(1)), rep((val & (mot == 1)).sum(1))]
        bm, dm, dx_ = [], [], np.zeros((B, K))
        for j, X in enumerate((0, 10, 20)):
            yc = section_y(poses, X)
            div_l, div_r, bnd_l, bnd_r = [mp[:, 4 + 4 * j + q][:, None] for q in range(4)]
            bm.append(np.fmin(bnd_l - yc, bnd_r + yc) - HW)
            dm.append(np.fmin(div_l - yc, div_r + yc) - HW)
            dx_ += ((yc > div_l) | (yc < -div_r)).astype(float)
        bm = np.stack(bm, -1); dm = np.stack(dm, -1)
        F += [np.where(np.isnan(bm).all(-1), CAP_MAP, np.nanmin(np.where(np.isnan(bm), np.inf, bm), -1)).clip(-CAP_MAP, CAP_MAP),
              np.where(np.isnan(dm).all(-1), CAP_MAP, np.nanmin(np.where(np.isnan(dm), np.inf, dm), -1)).clip(-CAP_MAP, CAP_MAP), dx_]
        xr = np.where(np.abs(poses[..., 1]) < 1.5, poses[..., 0], 0.0).max(-1)
        F += [xr - mp[:, 16][:, None], rep(mp[:, 1]), rep(mp[:, 2]), rep(mp[:, 3])]
        lon = A["lon"][ai]; lat = A["lat"][ai]
        F += [rep(lon == k) for k in range(4)] + [rep(lat == k) for k in range(5)]
        ve = np.hypot(*(poses[:, :, T - 1, :2] - poses[:, :, T - 2, :2]).transpose(2, 0, 1)) / 0.5
        F += [ve, ve - v0_all[sl][:, None]]
        diff = np.linalg.norm(poses[..., :2] - act[:, None], axis=-1)
        ade = diff.mean(-1)
        F += [ade, diff[..., -1], poses[:, :, T - 1, 0] - act[:, None, T - 1, 0], poses[:, :, T - 1, 1] - act[:, None, T - 1, 1],
              np.argsort(np.argsort(ade, 1), 1) / float(K - 1),
              rep(np.linalg.norm(np.diff(np.concatenate([np.zeros((B, 1, 2)), act], 1), axis=1), axis=-1).sum(-1))]
        blk = np.stack([np.asarray(f, float) for f in F], -1)
        assert blk.shape == (B, K, NF), blk.shape
        if not np.isfinite(blk).all():
            bad = np.where(~np.isfinite(blk))
            raise RuntimeError(f"비유한 언어 특징: 열 {sorted(set(LANG_NAMES[k] for k in bad[2]))}")
        out[sl] = blk
    return out


def shuffle_index(logs, own, seed=0):
    """langfeat.shuffle_index 와 같은 규칙(로그 단위 고정점 없는 순열): token i → 다른 로그의 (로그 안 위치 mod 길이) token 의 답 행."""
    ul = np.unique(logs)
    order = np.random.default_rng(seed).permutation(len(ul))
    target = {ul[order[k]]: ul[order[(k + 1) % len(ul)]] for k in range(len(ul))}
    rows = {lg: np.where(logs == lg)[0] for lg in ul}
    out = np.empty(len(own), int)
    for lg in ul:
        src, dst = rows[lg], rows[target[lg]]
        assert target[lg] != lg
        out[src] = own[dst[np.arange(len(src)) % len(dst)]]
    return out
