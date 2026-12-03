# 신규 사본(2026-12-03 22시대): tools/teacher_geom_calib/tracks.py 무수정 복사 — v4H reghead 입력용 보정(사전 등록 c2_final_v4h 추가 등록 A1). 경로는 같은 폴더 tgc_common.py 가 정한다.
# 신규(2026-12-01): 교사 칸 시간 연결·궤적 속도·평활 위치(사전 등록 §4). CPU 전용, GT 를 읽지 않는다.
"""입력: 칸 표 S(교사 출력 열만 사용), 프레임 표 F(장면·순서·시각·lidar→global).
연결: 인접 키프레임 (t−1, t) 같은 클래스 칸끼리 비용 ‖P_t − (P_{t−1} + V̄Δt)‖ ≤ g 인 쌍을 비용 오름차순 탐욕 1:1.
궤적: 인과(과거 W + 현재) 또는 양방향(앞뒤 W) 점의 전역 위치 대 시각 직선 최소제곱 → 기울기(라이다 축 속도)·현재 시각 값(평활 위치)."""
import numpy as np


def global_xy(S, F):
    """칸 전역 위치(z=0)와 텍스트 속도의 전역 회전. na 속도 → 0(연결 예측에만)."""
    fi = F.set_index("token")
    R = np.stack(fi.loc[S.token, "R"].to_numpy()); t = np.stack(fi.loc[S.token, "t"].to_numpy())
    p = np.stack([S.x.to_numpy(float), S.y.to_numpy(float), np.zeros(len(S))], 1)
    P = np.einsum("nij,nj->ni", R, p) + t
    v = np.stack([np.nan_to_num(S.tvx.to_numpy(float)), np.nan_to_num(S.tvy.to_numpy(float)), np.zeros(len(S))], 1)
    V = np.einsum("nij,nj->ni", R, v)
    return P[:, :2], V[:, :2], R


def link(S, F, gate, pred):
    """반환 prev (n,) int: 직전 프레임 연결 칸의 행 번호(없음 −1), cost (n,) 연결 비용."""
    S = S.reset_index(drop=True)
    P, V, _ = global_xy(S, F)
    ts = S.ts.to_numpy(np.int64) * 1e-6
    prev = np.full(len(S), -1, np.int64); cost = np.full(len(S), np.nan)
    rows_by_tok = S.groupby("token").indices
    Fs = F.sort_values(["scene", "k"])
    names = S.name.to_numpy()
    toks = Fs.token.to_numpy(); scs = Fs.scene.to_numpy()
    for a in range(1, len(Fs)):
        if scs[a] != scs[a - 1]:
            continue
        ia = rows_by_tok.get(toks[a - 1]); ib = rows_by_tok.get(toks[a])
        if ia is None or ib is None:
            continue
        dt = ts[ib[0]] - ts[ia[0]]
        Vb = (V[ia][:, None] + V[ib][None]) / 2 if pred == "txt" else 0.0
        D = np.linalg.norm(P[ib][None] - (P[ia][:, None] + Vb * dt), axis=2)
        D = np.where(names[ia][:, None] == names[ib][None], D, np.inf)
        ui, uj = set(), set()
        for f in np.argsort(D, axis=None):
            i, j = np.unravel_index(f, D.shape)
            if D[i, j] > gate:
                break
            if i in ui or j in uj:
                continue
            ui.add(i); uj.add(j); prev[ib[j]] = ia[i]; cost[ib[j]] = D[i, j]
    return prev, cost


def track_fit(S, F, prev, W, causal=True):
    """칸마다 궤적 점으로 직선 적합. 반환 dict: n_pts, vx, vy(라이다 축), sx, sy(평활 위치, 라이다 축), rms(점 ≥ 3), n_past."""
    S = S.reset_index(drop=True)
    P, _, R = global_xy(S, F)
    ts = S.ts.to_numpy(np.int64) * 1e-6
    nxt = np.full(len(S), -1, np.int64)
    nxt[prev[prev >= 0]] = np.where(prev >= 0)[0]
    n = len(S)
    out = dict(n_pts=np.ones(n, int), n_past=np.zeros(n, int), vx=np.full(n, np.nan), vy=np.full(n, np.nan),
               sx=S.x.to_numpy(float).copy(), sy=S.y.to_numpy(float).copy(), rms=np.full(n, np.nan))
    for i in range(n):
        idx = [i]; c = i
        for _ in range(W):
            c = prev[c]
            if c < 0:
                break
            idx.append(c)
        out["n_past"][i] = len(idx) - 1
        if not causal:
            c = i
            for _ in range(W):
                c = nxt[c]
                if c < 0:
                    break
                idx.append(c)
        if len(idx) < 2:
            continue
        tt = ts[idx] - ts[i]; pp = P[idx]
        A = np.stack([np.ones(len(tt)), tt], 1)
        coef, *_ = np.linalg.lstsq(A, pp, rcond=None)      # (2, 2): 절편(현재 시각 값), 기울기
        vg = np.array([coef[1, 0], coef[1, 1], 0.0]); pg = np.array([coef[0, 0] - P[i, 0], coef[0, 1] - P[i, 1], 0.0])
        vl = R[i].T @ vg; dl = R[i].T @ pg
        out["vx"][i], out["vy"][i] = vl[0], vl[1]
        out["sx"][i] += dl[0]; out["sy"][i] += dl[1]
        out["n_pts"][i] = len(idx)
        if len(idx) >= 3:
            out["rms"][i] = float(np.sqrt(np.mean(np.sum((A @ coef - pp) ** 2, 1))))
    return out
