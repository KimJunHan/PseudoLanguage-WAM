# 수정(2026-12-02): B2D GRPO = NAVSIM safe 레시피(grpo_safe_20261116)를 B2D 에 적용(사용자 규칙 12-02 18시) — 새 파일.
#   설계 docs/b2d_grpo_navsimrecipe_20261202.md §2. 기존 파일 무수정(평가기 함수·LaneStore 는 import).
"""B2D 하위 점수 → NAVSIM safe 보상과 같은 함수꼴(advantage.weighted_reward 그대로 호출).

보상 r = nc·dac·ddc·tlc × (5·ep + 10·ttc + 2·lk + 2·hc + 5·ec·v) / (19 + 5·v)        (NAVSIM safe 와 같은 식·같은 가중)
하위 점수 대응(후보 (K, 6, 2) 누적 경유점, 라이다 프레임 +y 전방, 0.5 s 간격):
  nc  ↔ 새 충돌 없음: B2D 개방루프 평가기 evaluate_single_coll 그대로, 새 충돌 = coll(x)[t] ∧ ¬coll(GT)[t] (평가기 규칙).
  dac ↔ 차로 안: 경유점이 GT 'Center' 중심선(b2d_map_infos.pkl) 거리 > D_OFF(2.0 m) 이면 이탈. 사람(GT) 필터: GT 자신이 이탈하면 1.
  ddc ↔ 계산 불가(역주행 판정 기준 없음 — GT 진행 방향 차로 정보만으로는 반대 차로 판정 근거가 약함) → 1 (곱에서 중립).
  tlc ↔ 계산 불가(B2D infos 에 신호등 상태·정지선 없음) → 1.
  ep  ↔ 진행 비율(GT 경로 호 길이 사영, tools/b2d/grpo/b2d_reward.progress_ratio 그대로).
  ttc ↔ 등속 투영 충돌: 경유점 j 속도 v_j = (x_j − x_{j−1})/0.5 (‖v‖ > 0.5 m/s), δ ∈ {0.5, 1.0} s 뒤 x_j + v_j δ 가 점유 t = j + δ/0.5 (≤ 5) 와
        겹치고 GT 는 그 시점 충돌 아님 → 실패. 실패 경유점 = 첫 j. 사람 필터(GT 실패면 1). 3 s 수평선 밖 투영은 판정 안 함.
  lk  ↔ 방향 일치 중심선(선분 방향 · 경유점 진행 방향 ≥ 0.5) 횡거리 > 0.5 m 가 연속 4 경유점(2 s) → 실패(시작 경유점). 사람 필터.
        5 m 안에 방향 일치 선분 없음 = 횡거리 5 m(MAX_LAT) 로 본다(기록).
  hc  ↔ NAVSIM 6 개 편안함 한계(공식 상수 그대로) — 위치열 [가상 이력 2 점(현재 속력·종가속 등가속 역산), 원점, 경유점 6] 의
        유한 차분(np.gradient, 0.5 s) 종·횡가속·저크·종저크·요각속도·요각가속. 사람 필터.
  ec  ↔ 두 프레임 확장 편안함(공식 임계 0.7/0.5/0.1/0.1, RMS): 직전 step 같은 스트림 배포 궤적(0 < dt ≤ 0.5 s)을 현재 라이다 프레임으로 옮겨
        t = 0, 0.5, …, 2.5 s 에서 비교. 없으면 NaN → v = 0(NAVSIM 과 같은 처리).
주 실패(시간 커널 j_f, NAVSIM advantage.primary_failure 와 같은 규칙): fail_idx 7 열 [collision, ttc, offroad, direction, red_light, lk, comfort]
  (NAVSIM grpo_scorer FAIL_TYPES 순서), 곱 지표(collision·offroad) 중 가장 이른 것, 없으면 ttc. coll_front = 첫 새 충돌 시점의 점유 칸이
  자차 상자 앞쪽 절반(평가기 상자 중심 +0.5 m 보다 앞)에 있음.
④ 연속 성분 입력(NAVSIM §6 과 같은 정의): min_obj_dist_fs_m = 경유점별 자차 상자(평가기와 같은 축 정렬 상자)와 GT 물체(차량·보행자, 평가기 점유와
  같은 미래 위치·요) 다각형 거리의 최소, 자차 뒤 범퍼선 뒤에 통째로 있는 물체 제외(없으면 NaN); lat_dev_wp_m = 방향 일치 중심선 |횡거리| 평균.
G0 여유(sensitivity): collision_time_s(첫 새 충돌 0.5(j+1), 없으면 3.0), ttc_time_s(같은 규칙), drivable_margin_m = min_j (D_OFF − 중심선 거리).
"""
import numpy as np

import b2d_reward as RW      # tools/b2d/grpo (호출자가 sys.path 에 넣음)

T = 6
DT = 0.5
D_OFF = 2.0
MAX_LAT = 5.0
LK_DEV, LK_STEPS = 0.5, 4
DIR_COS = 0.5
TTC_V_MIN, TTC_DELTAS = 0.5, (0.5, 1.0)
HORIZON_S = 3.0
# NAVSIM pdm_comfort_metrics.py 공식 상수(navsim_ref 에서 옮김)
MAX_ABS_MAG_JERK, MAX_ABS_LAT_ACCEL, MAX_LON_ACCEL, MIN_LON_ACCEL = 8.37, 4.89, 2.40, -4.05
MAX_ABS_YAW_ACCEL, MAX_ABS_LON_JERK, MAX_ABS_YAW_RATE = 1.93, 4.13, 0.95
EC_THR = dict(acc=0.7, jerk=0.5, yaw_rate=0.1, yaw_accel=0.1)
V_STILL = 1.0   # 수정(2026-12-02): 저속 heading 잡음(요각속도 3 rad/s 오판) — 1 m/s 미만은 직전 heading 유지
VEH = list(range(14, 24))
HUM = list(range(2, 9))
SUB_KEYS = ["nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc"]       # NAVSIM grpo_scorer.SUBSCORES 순서


# ---------------------------------------------------------------- 평가기 상자 칸(evaluate_single_coll 과 같은 산술)
_FOOT = {}


def _foot(pm):
    if id(pm) in _FOOT:                                      # 수정(2026-12-02, 속도): 상자 칸은 상수 — 프로세스당 한 번
        return _FOOT[id(pm)]
    _FOOT[id(pm)] = _foot_calc(pm)
    return _FOOT[id(pm)]


def _foot_calc(pm):
    from skimage.draw import polygon
    bx = pm.bx.cpu().numpy() if hasattr(pm.bx, "cpu") else np.asarray(pm.bx)
    dx = pm.dx.cpu().numpy() if hasattr(pm.dx, "cpu") else np.asarray(pm.dx)
    pts = np.array([[-pm.H / 2. + 0.5, pm.W / 2.], [pm.H / 2. + 0.5, pm.W / 2.], [pm.H / 2. + 0.5, -pm.W / 2.], [-pm.H / 2. + 0.5, -pm.W / 2.]])
    pts = (pts - bx) / dx
    pts[:, [0, 1]] = pts[:, [1, 0]]
    rr, cc = polygon(pts[:, 1], pts[:, 0])
    rc = np.concatenate([rr[:, None], cc[:, None]], -1)
    center = (0.5 - bx[0]) / dx[0]                       # 상자 중심(전방 +0.5 m)의 전방 칸 좌표
    return rc, rr > center, dx


def hits(P, occ_np, pm, front=False):
    """P (n, 2) 위치, occ_np (n, 200, 200) bool → (n,) 겹침(평가기와 같은 산술·clip). front=True 면 앞쪽 절반 칸만."""
    rc, fr, dx = _foot(pm)
    if front:
        rc = rc[fr]
    P = np.asarray(P, np.float32).reshape(-1, 1, 2)
    tr = P[..., [1, 0]] / dx.astype(np.float32)
    tr = tr + rc
    r = np.clip((pm.bev_dimension[0] - tr[..., 0]).astype(np.int32), 0, pm.bev_dimension[0] - 1)
    c = np.clip(tr[..., 1].astype(np.int32), 0, pm.bev_dimension[1] - 1)
    n = len(P)
    return np.array([bool(occ_np[i, r[i], c[i]].any()) for i in range(n)])


# ---------------------------------------------------------------- 중심선

# 수정(2026-12-02, 스모크 실측 28 s/step ← 구 B2D 3.2 s): 점 288 × 선분 6,000 전체 거리 행렬(lane_axis 0.5 s/프레임, 주 스레드)이 원인.
#   선분 조각 길이 ≤ SEG_MAX(LaneStore 가 2 m 로 나눔)이므로 거리 ≤ r 인 선분은 중점이 r + SEG_MAX/2 안 → 중점 KD 트리 후보만 정확히 잰다(결과 동일).
SEG_MAX = 2.0


def _pairs(P, segs, r):
    """P (n, 2), segs (S, 2, 2) → (점 색인, 선분 색인, 거리, 선분 단위 방향) — 거리 ≤ r 일 수 있는 쌍만(정확 거리)."""
    from scipy.spatial import cKDTree
    a, b = segs[:, 0], segs[:, 1]
    d = b - a
    L = np.sqrt((d ** 2).sum(-1))
    # 수정(2026-12-02 20:15, s0 rc=1 실측 2.0038 m): LaneStore 는 세계 xy 길이로 2 m 조각을 나누는데, world2lidar 회전에 z(경사)가 섞여
    #   라이다 xy 길이가 2 m 를 조금 넘을 수 있다. 후보 반경을 실제 최대 조각 길이 L.max() 로 잡으므로(아래) 결과는 정확하다 — 2 m 고정 전제를 없앤다.
    #   다른 저장소(조각 나누기 없음)를 잘못 넘긴 경우만 잡는다.
    if L.max() > 2 * SEG_MAX:
        raise ValueError(f"중심선 조각 길이 {L.max():.4f} > {2 * SEG_MAX} — 조각 나누기 안 된 선분")
    lst = cKDTree(0.5 * (a + b)).query_ball_point(P, r + L.max() / 2 + 1e-6)
    # 수정(2026-12-02, 프로파일: 점당 후보 ~1,000 개라 파이썬 생성식 평탄화가 lane_axis 시간의 대부분) — 배열 이어 붙이기
    cnt = np.fromiter((len(x) for x in lst), np.int64, count=len(lst))
    pi = np.repeat(np.arange(len(P)), cnt)
    si = np.concatenate([np.asarray(x, np.int64) for x in lst]) if cnt.sum() else np.zeros(0, np.int64)
    if not len(pi):
        return pi, si, np.zeros(0), np.zeros((0, 2))
    L2 = np.maximum(L[si] ** 2, 1e-12)
    t = np.clip(((P[pi] - a[si]) * d[si]).sum(-1) / L2, 0, 1)
    dist = np.sqrt(((P[pi] - (a[si] + t[:, None] * d[si])) ** 2).sum(-1))
    return pi, si, dist, d[si] / np.sqrt(L2)[:, None]

def seg_dist_dir(pts, dirs, segs, cos_min=DIR_COS, r=MAX_LAT):
    """pts (n, 2), dirs (n, 2) 단위 진행 방향 → (무방향 최소 거리, 방향 일치 최소 거리) (n,) — r(5 m) 밖은 inf(호출자가 MAX_LAT 로 자름).
    BLAS 행렬곱 없이 원소 연산만(서버 OpenBLAS 결함 회피)."""
    P = np.asarray(pts, np.float64).reshape(-1, 2)
    da, dd = np.full(len(P), np.inf), np.full(len(P), np.inf)
    if len(segs) == 0:
        return da, dd
    pi, si, dist, u = _pairs(P, np.asarray(segs, np.float64), r)
    D = np.asarray(dirs, np.float64).reshape(-1, 2)
    ok = (D[pi] * u).sum(-1) >= cos_min
    np.minimum.at(da, pi, dist)
    np.minimum.at(dd, pi[ok], dist[ok])
    return da, dd


def heading_dirs(x, forward=(0.0, 1.0), min_move=0.05):
    """(K, T, 2) → (K, T, 2) 단위 진행 방향(b2d_policy.ego_axis_basis_b2d 의 lon 축과 같은 규칙)."""
    import b2d_policy as PO
    return PO.ego_axis_basis_b2d(x)[..., 0, :]


# ---------------------------------------------------------------- 편안함(유한 차분)
def kin(P):
    """P (K, n, 2) 0.5 s 간격 위치 → dict(lon_acc, lat_acc, jerk, lon_jerk, yaw_rate, yaw_acc, acc_mag) 각 (K, n)."""
    P = np.asarray(P, np.float64)
    v = np.gradient(P, DT, axis=1)
    sp = np.linalg.norm(v, axis=-1)
    th = np.arctan2(v[..., 1], v[..., 0])
    K, n = sp.shape
    for k in range(K):                                          # 정지 구간 heading = 가까운 이동 heading 유지
        mv = np.flatnonzero(sp[k] >= V_STILL)
        if len(mv) == 0:
            th[k] = np.pi / 2
            continue
        cur = th[k, mv[0]]
        for j in range(n):
            if sp[k, j] >= V_STILL:
                cur = th[k, j]
            th[k, j] = cur
    th = np.unwrap(th, axis=1)
    h = np.stack([np.cos(th), np.sin(th)], -1)
    nrm = np.stack([-np.sin(th), np.cos(th)], -1)
    a = np.gradient(v, DT, axis=1)
    lon = (a * h).sum(-1)
    lat = (a * nrm).sum(-1)
    jv = np.gradient(a, DT, axis=1)
    yr = np.gradient(th, DT, axis=1)
    return dict(lon_acc=lon, lat_acc=lat, jerk=np.linalg.norm(jv, axis=-1), lon_jerk=np.gradient(lon, DT, axis=1),
                yaw_rate=yr, yaw_acc=np.gradient(yr, DT, axis=1), acc_mag=np.linalg.norm(a, axis=-1))


def history_points(ego):
    """자차 이력 위치 (2, 2) = 1.0·0.5 s 전 라이다 원점을 현재 라이다 프레임으로 옮긴 값(NAVSIM 처럼 실제 이력).
    수정(2026-12-02, 스모크 실측): 처음엔 현재 속력·IMU 종가속으로 역산했으나 GT 의 83 %(43/52)가 hc 실패 — IMU 가속(−9 m/s² 등)과
      역산 이력·첫 경유점 사이 불연속이 원인. 실제 이력(infos 의 이전 프레임 world2lidar)으로 고쳤다. 경로 시작(이력 없음)만 등속 역산(v0, a0 = 0)."""
    if ego.get("hist") is not None:
        return np.asarray(ego["hist"], np.float64).reshape(2, 2)
    v0, a0 = float(ego["v0"]), 0.0
    tau = np.array([1.0, 0.5])
    y = -v0 * tau + 0.5 * a0 * tau ** 2
    return np.stack([np.zeros(2), y], -1)


def hc_ok(x, ego):
    """x (K, 6, 2) → (K,) bool: NAVSIM 6 개 한계 모두 만족(이력 2 점 + 원점 + 경유점)."""
    K = len(x)
    P = np.concatenate([np.broadcast_to(history_points(ego)[None], (K, 2, 2)), np.zeros((K, 1, 2)), x], 1)
    f = kin(P)
    ok = ((f["lon_acc"] > MIN_LON_ACCEL) & (f["lon_acc"] < MAX_LON_ACCEL)).all(1)
    ok &= (np.abs(f["lat_acc"]) < MAX_ABS_LAT_ACCEL).all(1)
    ok &= (np.abs(f["jerk"]) < MAX_ABS_MAG_JERK).all(1)
    ok &= (np.abs(f["lon_jerk"]) < MAX_ABS_LON_JERK).all(1)
    ok &= (np.abs(f["yaw_acc"]) < MAX_ABS_YAW_ACCEL).all(1)
    ok &= (np.abs(f["yaw_rate"]) < MAX_ABS_YAW_RATE).all(1)
    return ok


def ec_values(x, prev):
    """prev = None 또는 dict(traj (6, 2) 현재 라이다 프레임으로 옮긴 직전 배포 궤적, dt 초). → (K,) 1/0 또는 NaN."""
    K = len(x)
    if prev is None:
        return np.full(K, np.nan)
    dt = float(prev["dt"])
    if not 0 < dt <= 0.5 + 1e-9:
        raise ValueError(f"EC 프레임 간격 {dt} s — 0 < dt ≤ 0.5 위반")
    tq = np.arange(6) * DT                                       # 0, 0.5, …, 2.5 s (현재 시각 기준)
    pt = np.concatenate([np.asarray(prev["origin"], np.float64)[None], np.asarray(prev["traj"], np.float64)], 0)   # 직전 시각 −dt + 0.5 j
    ts = -dt + np.arange(7) * DT
    q = np.stack([np.interp(tq, ts, pt[:, 0]), np.interp(tq, ts, pt[:, 1])], -1)
    cur = np.concatenate([np.zeros((K, 1, 2)), np.asarray(x, np.float64)[:, :5]], 1)
    f1, f2 = kin(cur), kin(q[None])
    rms = lambda z: np.sqrt((z ** 2).mean(1))
    ok = (rms(f1["acc_mag"] - f2["acc_mag"]) <= EC_THR["acc"]) & (rms(f1["jerk"] - f2["jerk"]) <= EC_THR["jerk"])
    ok &= (rms(f1["yaw_rate"] - f2["yaw_rate"]) <= EC_THR["yaw_rate"]) & (rms(f1["yaw_acc"] - f2["yaw_acc"]) <= EC_THR["yaw_accel"])
    return ok.astype(np.float64)


# ---------------------------------------------------------------- 물체 거리(④ c)
def object_polys(boxes, attr):
    """평가기 get_birds_eye_view_label 과 같은 미래 위치·요(차량·보행자) → [(t, Polygon)]."""
    from shapely.geometry import Polygon
    b = np.asarray(boxes, np.float64).reshape(-1, 9).copy()
    at = np.asarray(attr, np.float64).reshape(-1, 34)
    if not len(b):
        return []
    fut = np.cumsum(at[:, :12].reshape(-1, 6, 2), 1)
    mask = at[:, 12:18]
    fyaw = np.cumsum(at[:, 28:34], 1)
    yaw0 = -1 * (b[:, 6] + np.pi / 2)
    fut = fut + b[:, None, :2]
    fyaw = fyaw + yaw0[:, None]
    out = []
    for i in range(len(b)):
        cat = int(at[i, 27])
        if cat not in VEH and cat not in HUM:
            continue
        L, W = b[i, 4], b[i, 3]
        cn = np.array([[L / 2, -L / 2, -L / 2, L / 2], [W / 2, W / 2, -W / 2, -W / 2]])
        for t in range(T):
            if mask[i, t] != 1:
                continue
            c, s = np.cos(fyaw[i, t]), np.sin(fyaw[i, t])
            xy = np.stack([c * cn[0] - s * cn[1] + fut[i, t, 0], s * cn[0] + c * cn[1] + fut[i, t, 1]], -1)
            out.append((t, Polygon(xy)))
    return out


def min_obj_dist_fs(x, polys, pm):
    """x (K, 6, 2) → (K,) 자차(평가기 축 정렬 상자)–물체 최소 거리, 뒤 범퍼선 뒤 물체 제외, 없으면 NaN."""
    from shapely.geometry import box as sbox
    K = len(x)
    out = np.full(K, np.nan)
    if not polys:
        return out
    H, W = pm.H, pm.W
    for k in range(K):
        best = np.inf
        for t, pg in polys:
            ex, ey = x[k, t]
            rear = ey - H / 2 + 0.5
            if pg.bounds[3] < rear:
                continue
            best = min(best, sbox(ex - W / 2, rear, ex + W / 2, ey + H / 2 + 0.5).distance(pg))
        out[k] = best if np.isfinite(best) else np.nan
    return out


# ---------------------------------------------------------------- 본체
def frame_metrics(cands, gt, boxes, attr, segs, ego, prev=None, pm=None, weights=None, c_terms=True):
    """한 프레임 후보 (K, 6, 2) → NAVSIM grpo_scorer 와 같은 이름의 출력 + 보상 r(weights 가 있으면)."""
    import torch
    pm = pm or RW.planning_metric()
    x = np.asarray(cands, np.float64)
    g = np.asarray(gt, np.float64)
    if x.ndim != 3 or x.shape[1:] != (T, 2) or not np.isfinite(x).all():
        raise ValueError(f"후보 {x.shape} / 비유한")
    K = len(x)
    segs = np.asarray(segs, np.float64).reshape(-1, 2, 2)
    occ = RW.occupancy(boxes, attr, pm)
    occ_np = occ.cpu().numpy().astype(bool)
    allx = np.concatenate([x, g[None]], 0)                               # 마지막 = GT(사람 필터용)
    n = len(allx)
    coll = np.stack([hits(allx[i], occ_np, pm) for i in range(n)])      # (n, 6)
    gt_col = coll[-1]
    new = coll & ~gt_col[None]
    first = np.where(new.any(1), new.argmax(1), -1)
    front = np.zeros(n, bool)
    for i in np.flatnonzero(first >= 0):
        t = first[i]
        front[i] = bool(hits(allx[i, t:t + 1], occ_np[t:t + 1], pm, front=True)[0])
    # ttc
    ttc_wp = np.full(n, -1)
    for i in range(n):
        prevp = np.concatenate([np.zeros((1, 2)), allx[i, :-1]], 0)
        v = (allx[i] - prevp) / DT
        for j in range(T):
            if ttc_wp[i] >= 0:
                break
            if np.linalg.norm(v[j]) <= TTC_V_MIN:
                continue
            for dl in TTC_DELTAS:
                s = j + int(round(dl / DT))
                if s > T - 1:
                    continue
                if not gt_col[s] and hits((allx[i, j] + v[j] * dl)[None], occ_np[s:s + 1], pm)[0]:
                    ttc_wp[i] = j
                    break
    # 중심선
    dirs = heading_dirs(allx)
    d_any, d_dir = seg_dist_dir(allx.reshape(-1, 2), dirs.reshape(-1, 2), segs)
    d_any, d_dir = d_any.reshape(n, T), np.minimum(d_dir.reshape(n, T), MAX_LAT)
    off = d_any > D_OFF
    off_wp = np.where(off.any(1), off.argmax(1), -1)
    dev = d_dir > LK_DEV
    lk_wp = np.full(n, -1)
    for i in range(n):
        for j in range(T - LK_STEPS + 1):
            if dev[i, j:j + LK_STEPS].all():
                lk_wp[i] = j
                break
    hc = hc_ok(allx, ego)
    prog = np.array([RW.progress_ratio(allx[i, -1], g)[0] for i in range(n)])
    # 사람 필터(NAVSIM EPDMS 와 같은 원칙: GT 가 실패한 지표는 모든 후보에서 1). nc 는 평가기 '새 충돌' 규칙이 이미 GT 시점을 뺀다.
    filt = dict(dac=bool(off_wp[-1] >= 0), ttc=bool(ttc_wp[-1] >= 0), lk=bool(lk_wp[-1] >= 0), hc=bool(not hc[-1]))
    xs = slice(0, K)
    sub = np.zeros((K, 8))
    sub[:, 0] = (first[xs] < 0)
    sub[:, 1] = 1.0 if filt["dac"] else (off_wp[xs] < 0)
    sub[:, 2] = 1.0
    sub[:, 3] = 1.0
    sub[:, 4] = prog[xs]
    sub[:, 5] = 1.0 if filt["ttc"] else (ttc_wp[xs] < 0)
    sub[:, 6] = 1.0 if filt["lk"] else (lk_wp[xs] < 0)
    sub[:, 7] = 1.0 if filt["hc"] else hc[xs]
    fail_idx = np.full((K, 7), -1, np.int64)
    fail_idx[:, 0] = first[xs]
    if not filt["ttc"]:
        fail_idx[:, 1] = ttc_wp[xs]
    if not filt["dac"]:
        fail_idx[:, 2] = off_wp[xs]
    if not filt["lk"]:
        fail_idx[:, 5] = lk_wp[xs]
    ec = ec_values(x, prev)
    o = dict(subscores=sub, ec=ec, fail_idx=fail_idx, fail_wp=fail_idx.copy(), coll_front=front[xs], filtered=filt,
             progress=prog[xs], no_new_coll=(first[xs] < 0), S=RW.progress_ratio(g[-1], g)[1]["S"],
             stationary=bool(RW.progress_ratio(g[-1], g)[1]["stationary"]),
             lat_dev_wp_m=d_dir[xs].mean(1), no_dir_lane_frac=float((d_dir[xs] >= MAX_LAT).mean()), n_segs=len(segs),
             collision_time_s=np.where(first[xs] >= 0, DT * (first[xs] + 1), HORIZON_S),
             ttc_time_s=np.where(ttc_wp[xs] >= 0, DT * (ttc_wp[xs] + 1), HORIZON_S),
             drivable_margin_m=(D_OFF - np.minimum(d_any[xs], MAX_LAT)).min(1),   # 5 m 밖은 5 m 로 자름(G0 여유)
             gt_sub=dict(off=int(off_wp[-1]), ttc=int(ttc_wp[-1]), lk=int(lk_wp[-1]), hc=bool(hc[-1]), coll=gt_col.tolist()))
    o["min_obj_dist_fs_m"] = min_obj_dist_fs(x, object_polys(boxes, attr), pm) if c_terms else np.full(K, np.nan)
    if weights is not None:
        import advantage as NAD          # tools/navsim/grpo/advantage.py (무수정) — NAVSIM safe 와 같은 함수
        o["r"] = NAD.weighted_reward(sub, ec, weights)
        # ③ 안내용 사람(GT) 궤적 보상: 새 충돌 없음(정의), 사람 필터로 dac·ttc·lk·hc = 1 이거나 GT 자체 판정, 진행 1, EC 는 같은 규칙
        gsub = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
        o["r_human"] = float(NAD.weighted_reward(gsub, ec_values(g[None], prev), weights)[0])
    return o


# ---------------------------------------------------------------- 작업자(spawn 풀)
def worker_init(root):
    import os
    import sys
    import torch
    torch.set_num_threads(1)
    for p in (root, os.path.join(root, "tools", "b2d", "grpo"), os.path.join(root, "tools", "navsim", "grpo"),
              os.path.join(root, "tools", "b2d", "grpo_nr")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(root)
    RW.planning_metric()


def score_job(job):
    """job = dict(key, weights, frames=[dict(tok, cands, gt, boxes, attr, segs, ego, prev)]) → dict(key, out={tok: frame_metrics})."""
    pm = RW.planning_metric()
    out = {}
    for f in job["frames"]:
        out[f["tok"]] = frame_metrics(f["cands"], f["gt"], f["boxes"], f["attr"], f["segs"], f["ego"], f.get("prev"), pm,
                                      job["weights"], c_terms=job.get("c_terms", True))
    return dict(key=job["key"], out=out)


# ---------------------------------------------------------------- 탐색 축(NAVSIM 차선축의 B2D 판)
def lane_axis(mu, segs, cos_min=DIR_COS, max_lat=MAX_LAT):
    """μ (..., 6, 2) → (E (..., 6, 2(lon, lat), 2(xy)), frac_lane). NAVSIM ar1.axis_basis(경유점을 PDM 중심선에 사영한 접선)의 B2D 판:
    경유점마다 GT 'Center' 선분 중 μ 진행 방향과 cos ≥ cos_min 이고 거리 ≤ max_lat 인 가장 가까운 선분의 방향을 lon 축으로 쓴다.
    그런 선분이 없는 경유점(교차로 밖 이탈·지도 공백)은 μ 접선(b2d_policy.ego_axis_basis_b2d)으로 둔다 — NAVSIM 의 out_of_range 와 같이 기록."""
    import b2d_policy as PO
    mu = np.asarray(mu, np.float64)
    E = PO.ego_axis_basis_b2d(mu).copy()
    shp = mu.shape[:-1]
    P = mu.reshape(-1, 2)
    Dm = E[..., 0, :].reshape(-1, 2)
    segs = np.asarray(segs, np.float64).reshape(-1, 2, 2)
    if len(segs) == 0:
        return E, 0.0
    pi, si, dist, u = _pairs(P, segs, max_lat)
    ok = ((Dm[pi] * u).sum(-1) >= cos_min) & (dist <= max_lat)
    pi, dist, u = pi[ok], dist[ok], u[ok]
    best = np.full(len(P), np.inf)
    np.minimum.at(best, pi, dist)
    has = np.isfinite(best)
    lon = Dm.copy()
    win = dist == best[pi]                                    # 같은 거리면 앞선 쌍(선분 색인 작은 쪽 — KD 목록 순서) 하나
    first = np.zeros(len(P), bool)
    for k in np.flatnonzero(win):
        if not first[pi[k]]:
            lon[pi[k]] = u[k]; first[pi[k]] = True
    lat = np.stack([-lon[:, 1], lon[:, 0]], -1)
    E = np.stack([lon, lat], -2).reshape(shp + (2, 2))
    return E, float(has.mean())


# ---------------------------------------------------------------- 단순화 중심선 저장소
SIMPLIFY_TOL = 0.02     # [m] Douglas–Peucker 허용 오차


def make_lane_store(map_pkl, tol=SIMPLIFY_TOL):
    """수정(2026-12-02, 프로파일 실측): 지도 'Center' 점열 간격이 0.05 m 라 5 m 반경 안 선분이 점마다 ~1,000 개 → 축·lk 거리 계산이
    step 당 수 초(주 스레드). 원인 자리(지나치게 촘촘한 점열)에서 고친다: 차선마다 shapely Douglas–Peucker(허용 오차 tol = 2 cm)로
    점을 줄인 뒤 LaneStore 와 같은 2 m 조각·격자 색인. 거리 오차 ≤ tol(D_OFF 2 m·lk 0.5 m 판정 대비 무시 가능, 시험 t_lanes_simplify 로 확인).
    LaneStore(tools/grpo_unified/b2d_reward_u.py, 무수정)의 __init__ 을 지도 사본에 대해 그대로 부른다."""
    import pickle  # 저장소 자체 지도 pkl(신뢰 자료)
    from shapely.geometry import LineString
    from b2d_reward_u import LaneStore
    maps = pickle.load(open(map_pkl, "rb"))
    n0 = n1 = 0
    for name, mi in maps.items():
        pts_new = []
        for pts, typ in zip(mi["lane_points"], mi["lane_types"]):
            p = np.asarray(pts, np.float64)
            if typ == "Center" and len(p) > 2:
                q = np.asarray(LineString(p[:, :2]).simplify(tol, preserve_topology=False).coords)
                z = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(p)), p[:, 2]) if p.shape[1] >= 3 else None
                n0 += len(p); n1 += len(q)
                p = np.concatenate([q, z[:, None]], 1) if z is not None else q
            pts_new.append(p)
        mi["lane_points"] = pts_new
    import tempfile
    import os
    fd, tmp = tempfile.mkstemp(suffix=".pkl")
    os.close(fd)
    try:
        with open(tmp, "wb") as f:
            pickle.dump(maps, f, protocol=pickle.HIGHEST_PROTOCOL)
        del maps
        st = LaneStore(tmp)
    finally:
        os.remove(tmp)
    st.simplify = dict(tol=tol, points_before=n0, points_after=n1)
    return st
