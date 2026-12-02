# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 §7.2 (1) — 모델 자체 예측 지도 기반 후보 기하 특징(배포 가능: 모델 출력만 씀). 기존 소스 무수정.
"""덤프 폴더(dump_*_map.py 산출 modes.npz: modes16 (n,16,8,2) 라이다 좌표 m, map_pts (n,64,20,2), map_scores, map_labels, lidar2ego)
→ 후보 16 개마다 지도 특징 (n,16,F) 을 <dir>/mapfeat.npz 로 저장(tokens 포함). 지도 요소는 점수 ≥ 0.3 만, lidar2ego 로 ego 좌표 변환
(궤적도 같은 변환). 클래스(configs/navsim/v2_teacher/stage2/train.py map_class_names): 0 ped_crossing, 1 divider, 2 boundary.
모델은 차선 중심선을 내지 않으므로 '가장 가까운 차선'은 divider 로 대신한다(문서 §7.2 의 중심선 → 구분선, 변경 기록에 적음).
특징(F = 11):
  0 bnd_min      궤적 8 점 → 도로 경계 선분 최소 거리(없으면 CAP)
  1 bnd_min_2s   끝 2 s(점 4–7) 만
  2 bnd_cross    궤적 꺾은선(원점 → 8 점) 이 경계 선분과 교차하는 횟수
  3 div_mean     8 점 → 가장 가까운 구분선 거리 평균(없으면 CAP)
  4 div_max      같은 값 최대
  5 ang_mean     궤적 진행 방향 vs 가장 가까운 구분선 선분 방향 차(0–π/2) 평균(이동 < 0.1 m 구간은 0)
  6 ang_max      같은 값 최대
  7 ped_min      8 점 → 횡단보도 최소 거리(없으면 CAP)
  8 n_bnd        token 의 경계 요소 수(점수 ≥ 0.3)
  9 n_div        구분선 요소 수
 10 bnd_min_end  끝점(점 7)의 경계 거리
사용: python tools/navsim/epdms92/mapfeat92.py <dump_dir> [<dump_dir> ...]
"""
import os
import sys
import time

import numpy as np

THR = 0.3
CAP = 30.0
NAMES = ["bnd_min", "bnd_min_2s", "bnd_cross", "div_mean", "div_max", "ang_mean", "ang_max", "ped_min", "n_bnd", "n_div", "bnd_min_end"]
F = len(NAMES)


def seg_dist(P, A, B, M):
    """P (b,q,2) 점, 선분 A,B (b,s,2), M (b,s) 유효 → 점마다 최소 거리 (b,q), 그 선분 색인 (b,q)."""
    AB = B - A                                                     # (b,s,2)
    L2 = np.maximum((AB ** 2).sum(-1), 1e-9)                       # (b,s)
    AP = P[:, :, None, :] - A[:, None]                             # (b,q,s,2)
    t = np.clip((AP * AB[:, None]).sum(-1) / L2[:, None], 0, 1)    # (b,q,s)
    D = np.linalg.norm(AP - t[..., None] * AB[:, None], axis=-1)
    D = np.where(M[:, None], D, np.inf)
    j = D.argmin(-1)
    return np.take_along_axis(D, j[..., None], -1)[..., 0], j


def cross_count(P0, P1, A, B, M):
    """궤적 선분 P0→P1 (b,q,2), 지도 선분 A→B (b,s,2) → 엄밀 교차 수 (b,)… 궤적 선분별 합 (b,q)."""
    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])
    p0, p1 = P0[:, :, None], P1[:, :, None]
    a, b = A[:, None], B[:, None]
    o1, o2 = orient(p0, p1, a), orient(p0, p1, b)
    o3, o4 = orient(a, b, p0), orient(a, b, p1)
    X = (o1 * o2 < 0) & (o3 * o4 < 0) & M[:, None]
    return X.sum(-1)


def compact(A, B, M):
    """유효 선분만 앞으로 모아 폭 = 묶음 안 최대 유효 수(≥ 1)로 줄인다(결과 동일, 속도용)."""
    w = max(int(M.sum(1).max()), 1)
    o = np.argsort(~M, 1, kind="stable")[:, :w]
    g = lambda X: np.take_along_axis(X, o[..., None].repeat(2, -1), 1)
    return g(A), g(B), np.take_along_axis(M, o, 1)


def features_chunk(modes, mp, ms, ml, l2e):
    """modes (b,16,8,2), mp (b,64,20,2), ms (b,64), ml (b,64), l2e (b,4,4) → (b,16,F)."""
    b = len(modes)
    R, t = l2e[:, :2, :2].astype(np.float32), l2e[:, :2, 3].astype(np.float32)
    tr = np.einsum("bij,bkpj->bkpi", R, modes.astype(np.float32)) + t[:, None, None]
    pts = np.einsum("bij,bepj->bepi", R, mp.astype(np.float32)) + t[:, None, None]
    A, Bp = pts[:, :, :-1], pts[:, :, 1:]                                         # (b,64,19,2)
    valid = (ms >= THR)
    A = A.reshape(b, -1, 2); Bp = Bp.reshape(b, -1, 2)
    cls = np.repeat(ml, 19, 1); vv = np.repeat(valid, 19, 1)
    Mb, Md, Mp = vv & (cls == 2), vv & (cls == 1), vv & (cls == 0)
    P = tr.reshape(b, 128, 2)
    out = np.zeros((b, 16, F))
    Ab, Bb, Mb = compact(A, Bp, Mb); Ad, Bd, Md = compact(A, Bp, Md); Ap, Bpp, Mp = compact(A, Bp, Mp)
    db, _ = seg_dist(P, Ab, Bb, Mb); db = np.minimum(db, CAP).reshape(b, 16, 8)
    out[..., 0] = db.min(-1); out[..., 1] = db[..., 4:].min(-1); out[..., 10] = db[..., 7]
    P0 = np.concatenate([np.repeat(t[:, None, None], 16, 1), tr[:, :, :-1]], 2).reshape(b, 128, 2)
    out[..., 2] = cross_count(P0, P, Ab, Bb, Mb).reshape(b, 16, 8).sum(-1)
    dd, jd = seg_dist(P, Ad, Bd, Md)
    has_d = Md.any(1)
    dd = np.minimum(dd, CAP).reshape(b, 16, 8)
    out[..., 3] = dd.mean(-1); out[..., 4] = dd.max(-1)
    seg = (np.take_along_axis(Bd, jd.reshape(b, 128, 1).repeat(2, -1), 1) - np.take_along_axis(Ad, jd.reshape(b, 128, 1).repeat(2, -1), 1))
    mv = (P - P0)
    nm, ns = np.linalg.norm(mv, axis=-1), np.linalg.norm(seg, axis=-1)
    cosv = np.abs((mv * seg).sum(-1)) / np.maximum(nm * ns, 1e-9)
    ang = np.arccos(np.clip(cosv, 0, 1))
    ang = np.where((nm > 0.1) & has_d[:, None], ang, 0.0).reshape(b, 16, 8)
    out[..., 5] = ang.mean(-1); out[..., 6] = ang.max(-1)
    dp, _ = seg_dist(P, Ap, Bpp, Mp); out[..., 7] = np.minimum(dp, CAP).reshape(b, 16, 8).min(-1)
    out[..., 8] = (valid & (ml == 2)).sum(1)[:, None]; out[..., 9] = (valid & (ml == 1)).sum(1)[:, None]
    assert np.isfinite(out).all()
    return out.astype(np.float32)


def run_dir(d, chunk=150):
    outp = os.path.join(d, "mapfeat.npz")
    if os.path.exists(outp):
        return outp
    z = np.load(os.path.join(d, "modes.npz"))
    for k in ("map_pts", "map_scores", "map_labels", "lidar2ego"):
        if k not in z.files:
            raise RuntimeError(f"{d}: 지도 키 {k} 없음")
    n = len(z["tokens"])
    modes, mp, ms, ml, l2e = z["modes16"], z["map_pts"], z["map_scores"], z["map_labels"], z["lidar2ego"]
    if not np.allclose(l2e[:, 3], [0, 0, 0, 1]):
        raise RuntimeError("lidar2ego 마지막 행 이상")
    out = np.zeros((n, 16, F), np.float32)
    t0 = time.time()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        out[s:e] = features_chunk(modes[s:e], mp[s:e], ms[s:e], ml[s:e], l2e[s:e])
    np.savez(outp, tokens=z["tokens"], mf=out, names=np.array(NAMES), thr=THR, cap=CAP)
    print(f"{d}: {n} token {time.time() - t0:.0f}s, 평균 {dict(zip(NAMES, np.round(out.reshape(-1, F).mean(0), 3)))}", flush=True)
    return outp


def self_test():
    """작은 손 계산 사례: 경계 y = 2 (x 0→20), 궤적 직진 y=0 → bnd_min 2, 교차 0; 궤적 y 0→3.6 대각 → 교차 1."""
    modes = np.zeros((1, 16, 8, 2)); modes[0, :, :, 0] = np.arange(1, 9) * 2.0
    modes[0, 1, :, 1] = np.arange(1, 9) * 0.45
    mp = np.zeros((1, 64, 20, 2)); mp[0, 0, :, 0] = np.linspace(0, 20, 20); mp[0, 0, :, 1] = 2.0
    mp[0, 1, :, 0] = np.linspace(0, 20, 20); mp[0, 1, :, 1] = -1.0
    ms = np.zeros((1, 64)); ms[0, :2] = 0.9; ml = -np.ones((1, 64), int); ml[0, 0] = 2; ml[0, 1] = 1
    f = features_chunk(modes, mp, ms, ml, np.eye(4)[None])
    assert abs(f[0, 0, 0] - 2.0) < 1e-6 and f[0, 0, 2] == 0, f[0, 0]
    assert f[0, 1, 2] == 1 and abs(f[0, 0, 3] - 1.0) < 1e-6 and abs(f[0, 0, 5]) < 1e-6, f[0, 1]
    assert f[0, 0, 7] == CAP and f[0, 0, 8] == 1 and f[0, 0, 9] == 1
    print("self_test ok")


if __name__ == "__main__":
    self_test()
    for d in sys.argv[1:]:
        run_dir(d)
