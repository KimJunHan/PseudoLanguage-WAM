# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02): 데이터셋 공통 선택 스택 — 기하 특징(④ 에이전트 기하)·운동학 쌍 특징(② EC)·일반 EC 라벨.
"""ag_block: tools/navsim/epdms91/agfeat.features_block 의 데이터셋 공통판(입력을 자차 좌표 배열로 받음).
  NAVSIM 어댑터가 라이다→ego 변환한 배열을 넘기면 agfeat 와 비트 동일(parity_navsim.py 단언).
kin_features: ec_lib.kin_features 의 K·T·간격 일반화판(K=16, T=8, dt=0.5, 프레임 간격 1 걸음에서 원본과 같은 식).
ec_label_waypoints: EC 정답이 없는 데이터셋(nuScenes·B2D)용 — PDM EC 와 같은 문턱(가속도 0.7·저크 0.5·요각속도 0.1·요각가속도 0.1)을
  0.1 s 선형 보간 경유점의 유한 차분 특징 RMS 차에 적용. NAVSIM 은 공식 EC(PDM 시뮬 상태)를 그대로 라벨로 쓴다(데이터셋 라벨 정의).
"""
import numpy as np


def _pt_rect(px, py, xa, xb, hw):
    dx = np.maximum(np.maximum(xa - px, 0.0), px - xb)
    dy = np.maximum(np.abs(py) - hw, 0.0)
    return np.hypot(dx, dy)


def headings(pos, yaw0):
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


def clearance(poses, apos, ahd, L, W, rect):
    """poses (B,Kc,T,3) ego(방위 포함), apos (B,A,M,T,2), ahd (B,A,M,T), L/W (B,A), rect = (XA, XB, HW) 자차 사각형(궤적 원점 기준)
    → 여유 (B,Kc,A,M,T)."""
    XA, XB, HW = rect
    px, py, ph = poses[..., 0], poses[..., 1], poses[..., 2]
    sx = np.array([0.5, 0.5, -0.5, -0.5, 0.0]); sy = np.array([0.5, -0.5, 0.5, -0.5, 0.0])
    Lb, Wb = L[:, :, None, None, None], W[:, :, None, None, None]
    c, s = np.cos(ahd)[..., None], np.sin(ahd)[..., None]
    ox = apos[..., 0][..., None] + c * (Lb * sx) - s * (Wb * sy)
    oy = apos[..., 1][..., None] + s * (Lb * sx) + c * (Wb * sy)
    P = lambda a: a[:, None]
    E = lambda a: a[:, :, None, None, :, None]
    dx = P(ox) - E(px); dy = P(oy) - E(py)
    cp, sp = np.cos(E(ph)), np.sin(E(ph))
    d1 = _pt_rect(cp * dx + sp * dy, -sp * dx + cp * dy, XA, XB, HW).min(-1)
    ex = np.array([XA, XA, XB, XB]); ey = np.array([HW, -HW, HW, -HW])
    cph, sph = np.cos(ph)[..., None], np.sin(ph)[..., None]
    EX = px[..., None] + cph * ex - sph * ey; EY = py[..., None] + sph * ex + cph * ey
    qx = EX[:, :, None, None] - apos[..., 0][:, None, ..., None]
    qy = EY[:, :, None, None] - apos[..., 1][:, None, ..., None]
    co, so = np.cos(ahd)[:, None, ..., None], np.sin(ahd)[:, None, ..., None]
    ux = co * qx + so * qy; uy = -so * qx + co * qy
    Lh = L[:, None, :, None, None, None] / 2; Wh = W[:, None, :, None, None, None] / 2
    d2 = _pt_rect(ux, uy, -Lh, Lh, Wh).min(-1)
    return np.minimum(d1, d2)


AG_NAMES = ["ag_cmin_top1", "ag_cmin_top1_1p5", "ag_tmin", "ag_nclose", "ag_cmin_any", "ag_pcoll", "ag_cmin_static",
            "ag_cmin_moving", "ag_cmin_vru", "ag_tcontact", "sc_nag", "sc_nag20", "sc_nmoving"]


def ag_block(poses, sc, ctr, yaw0, vel, L, W, vru, tj, tsc, rect, dt=0.5, thr=0.3, cap=10.0):
    """모델 자신의 예측 에이전트 × 후보 기하 (B,Kc,13).
    poses (B,Kc,T,3) 후보(ego, 방위), sc (B,A) 검출 점수, ctr (B,A,2) 상자 중심 ego, yaw0 (B,A) 상자 방위 ego, vel (B,A,2) ego 속도,
    L/W (B,A) 진행 방향 길이·폭(호출자가 ≥ 0.1 로 자름), vru (B,A) 보행자·자전거 표시, tj (B,A,M,T,2) 운동 예측 절대 위치 ego(후보와 같은 시각 dt·T),
    tsc (B,A,M) 모드 확률(정규화 전), rect 자차 사각형."""
    B, Kc, T = poses.shape[:3]
    horizon = T * dt
    valid0 = sc >= thr
    Kw = max(int(valid0.sum(1).max()), 1)
    o = np.argsort(~valid0, 1, kind="stable")[:, :Kw]
    g = lambda X: np.take_along_axis(X, o.reshape(o.shape + (1,) * (X.ndim - 2)), 1)
    valid = g(valid0)
    ctr, yaw0, vel, L, W, vru, tj, tsc = g(ctr), g(yaw0), g(vel), g(L), g(W), g(vru), g(tj), g(tsc)
    full = np.concatenate([np.broadcast_to(ctr[:, :, None, None], tj.shape[:3] + (1, 2)), tj], 3)
    hd = headings(full, yaw0)[..., 1:]
    cl = clearance(poses, tj, hd, L, W, rect)
    cl = np.where(valid[:, None, :, None, None], cl, np.inf)
    top = tsc.argmax(-1)
    clt = np.take_along_axis(cl, top[:, None, :, None, None], 3)[:, :, :, 0]
    capf = lambda v: np.minimum(v, cap)
    mt = clt.min(2)
    n15 = int(round(1.5 / dt))
    F = [capf(mt.min(-1)), capf(mt[..., :n15].min(-1)), (np.argmin(mt, -1) + 1) * dt / horizon,
         (clt.min(-1) < 0.5).sum(-1).astype(float), capf(cl.min((2, 3, 4)))]
    pm = tsc / np.maximum(tsc.sum(-1, keepdims=True), 1e-9)
    hit = (cl.min(-1) < 0.3).astype(float)
    F.append((hit * pm[:, None]).sum(-1).max(-1) if Kw else np.zeros((B, Kc)))
    stat = np.broadcast_to(ctr[:, :, None, None], (B, Kw, 1, T, 2))
    cls_ = clearance(poses, stat, np.broadcast_to(yaw0[:, :, None, None], (B, Kw, 1, T)), L, W, rect)[:, :, :, 0]
    F.append(capf(np.where(valid[:, None, :, None], cls_, np.inf).min((2, 3))))
    spd = np.hypot(vel[..., 0], vel[..., 1])
    for m in (spd > 0.5, vru):
        F.append(capf(np.where(m[:, None, :, None], clt, np.inf).min((2, 3))))
    hitt = mt < 0.3
    F.append(np.where(hitt.any(-1), (np.argmax(hitt, -1) + 1) * dt, horizon + 1.0) / horizon)
    rep = lambda v: np.repeat(np.asarray(v, float)[:, None], Kc, 1)
    F += [rep(valid.sum(1)), rep((valid & (np.hypot(ctr[..., 0], ctr[..., 1]) < 20)).sum(1)), rep((valid & (spd > 0.5)).sum(1))]
    blk = np.stack([np.asarray(f, float) for f in F], -1)
    if not np.isfinite(blk).all():
        bad = np.where(~np.isfinite(blk))
        raise RuntimeError(f"비유한 에이전트 특징: 열 {sorted(set(AG_NAMES[k] for k in bad[2]))}")
    return blk


# ------------------------------------------------------------------ ② EC: 운동학 쌍 특징(배포 가능: 모델 출력 + 자차 상태)
N_KIN = 12
KIN_NAMES = ["rms_dv", "rms_da", "rms_dw", "rms_dwd", "max_da", "max_dw", "pos_rms", "pos_end", "v0_cur_minus_ego", "v0_prev_minus_ego",
             "ego_speed", "ego_acc"]


def profiles(P, dt):
    z = np.zeros(P.shape[:-2] + (1, 3))
    Q = np.concatenate([z, P], -2)
    dxy = np.diff(Q[..., :2], axis=-2)
    v = np.linalg.norm(dxy, axis=-1) / dt
    dh = (np.diff(Q[..., 2], axis=-1) + np.pi) % (2 * np.pi) - np.pi
    w = dh / dt
    return v, np.diff(v, axis=-1) / dt, w, np.diff(w, axis=-1) / dt


def to_cur_frame(P_prev, ego_prev, ego_cur):
    xp, yp, hp = ego_prev[:3]
    xc, yc, hc = ego_cur[:3]
    gx = xp + np.cos(hp) * P_prev[..., 0] - np.sin(hp) * P_prev[..., 1]
    gy = yp + np.sin(hp) * P_prev[..., 0] + np.cos(hp) * P_prev[..., 1]
    dx, dy = gx - xc, gy - yc
    x = np.cos(hc) * dx + np.sin(hc) * dy
    y = -np.sin(hc) * dx + np.cos(hc) * dy
    h = (P_prev[..., 2] + hp - hc + np.pi) % (2 * np.pi) - np.pi
    return np.stack([x, y, h], -1)


def kin_features(d, i, j_prev, dt=0.5, sh=1):
    """현재 token i 의 K 후보 × 직전 token 후보 j_prev → (K, 12). sh = 프레임 간격/걸음 간격(NAVSIM·nuScenes 2 Hz 키프레임 = 1).
    d['poses'] (n,K,T,3) 는 궤적 원점 기준 자차 좌표(방위 포함), d['ego'] (n,7) = 전역 [x, y, h, vx, vy, ax, ay](poses 와 같은 축 규약)."""
    p = d["prev"][i]
    Pc = d["poses"][i]
    Pp = d["poses"][p, j_prev]
    K, T = Pc.shape[:2]
    vc, ac, wc, wdc = profiles(Pc, dt)
    vp, ap, wp, wdp = profiles(Pp[None], dt)
    dv = vc[:, :T - sh] - vp[:, sh:T]
    da = ac[:, :T - 1 - sh] - ap[:, sh:T - 1]
    dw = wc[:, :T - sh] - wp[:, sh:T]
    dwd = wdc[:, :T - 1 - sh] - wdp[:, sh:T - 1]
    Pp_c = to_cur_frame(Pp[sh:T], d["ego"][p], d["ego"][i])
    dp = np.linalg.norm(Pc[:, :T - sh, :2] - Pp_c[None, :, :2], axis=-1)
    ev = float(np.hypot(*d["ego"][i, 3:5]))
    ea = float(np.hypot(*d["ego"][i, 5:7]))
    return np.stack([np.sqrt((dv ** 2).mean(1)), np.sqrt((da ** 2).mean(1)), np.sqrt((dw ** 2).mean(1)), np.sqrt((dwd ** 2).mean(1)),
                     np.abs(da).max(1), np.abs(dw).max(1), np.sqrt((dp ** 2).mean(1)), dp[:, -1],
                     vc[:, 0] - ev, np.full(K, vp[0, 1] - ev), np.full(K, ev), np.full(K, ea)], -1)


def kin_all(d, dt=0.5, sh=1):
    n, K = d["resc"].shape
    F = np.full((n, K, K, N_KIN), np.nan, np.float32)
    for i in range(n):
        if d["prev"][i] >= 0:
            for j in range(K):
                F[i, j] = kin_features(d, i, j, dt, sh)
    return F


def ec_pen_table(ec_model, F):
    n, K = F.shape[:2]
    rows = np.where(np.isfinite(F[:, 0, 0, 0]))[0]
    P = np.full(F.shape[:3], np.nan)
    if len(rows):
        P[rows] = ec_model.predict_proba(F[rows].reshape(-1, N_KIN))[:, 1].reshape(len(rows), K, K)
    return P


# ------------------------------------------------------------------ 일반 EC 라벨(경유점 기반, 공식 PDM 문턱)
EC_TH = np.array([0.7, 0.5, 0.1, 0.1])   # 가속도 크기, 저크, 요 각속도, 요 각가속도 (pdm_comfort_metrics.py:36–39)


def _comfort_series(P, dt, sub=0.1):
    """P (...,T,3) 원점 포함 전 경유점 → 0.1 s 선형 보간 위 [|a|, jerk, yaw_rate, yaw_accel] 시계열 (...,4,Ts)."""
    T = P.shape[-2]
    z = np.zeros(P.shape[:-2] + (1, 3))
    Q = np.concatenate([z, P], -2)
    t0 = np.arange(T + 1) * dt
    ts = np.arange(0, T * dt + 1e-9, sub)
    hq = np.unwrap(Q[..., 2], axis=-1)
    interp = lambda y: np.apply_along_axis(lambda r: np.interp(ts, t0, r), -1, y)
    x, y, h = interp(Q[..., 0]), interp(Q[..., 1]), interp(hq)
    vx, vy = np.gradient(x, sub, axis=-1), np.gradient(y, sub, axis=-1)
    ax, ay = np.gradient(vx, sub, axis=-1), np.gradient(vy, sub, axis=-1)
    a = np.hypot(ax, ay)
    j = np.gradient(a, sub, axis=-1)
    w = np.gradient(h, sub, axis=-1)
    wd = np.gradient(w, sub, axis=-1)
    return np.stack([a, j, w, wd], -2), ts


def ec_label_waypoints(Pc, Pp, dt, frame_dt, sub=0.1):
    """Pc (K,T,3) 현재 후보(현재 프레임), Pp (J,T,3) 직전 후보(직전 프레임 그대로 — 4 특징은 좌표계 불변) → EC (K,J) 1/0.
    겹침 = 직전 [frame_dt, T·dt] ↔ 현재 [0, T·dt − frame_dt]."""
    fc, ts = _comfort_series(Pc, dt, sub)
    fp, _ = _comfort_series(Pp, dt, sub)
    o = int(round(frame_dt / sub))
    a = fc[..., :len(ts) - o]
    b = fp[..., o:]
    rms = np.sqrt(np.mean((a[:, None] - b[None]) ** 2, -1))   # (K,J,4)
    return np.all(rms <= EC_TH, -1).astype(np.float64)
