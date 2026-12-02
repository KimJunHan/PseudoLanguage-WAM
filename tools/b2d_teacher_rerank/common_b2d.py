# 신규(2026-12-02): B2D 교사 토큰 계획 모드 재선택 머리 — 공용 정의(경로·교사 토큰 압축·라벨·지표). 사전 등록 docs/b2d_teacher_rerank_20261202.md.
"""nuScenes 통과본(tools/nusc_teacher_rerank, docs/nusc_teacher_rerank_result_20261202.md)의 B2D 판에서 쓰는 순수 함수만 둔다(모델·GPU 무관).
  teacher_tokens(h_by_folder, m_by_folder)   : 교사 7 폴더 은닉 → 601 토큰(context 1,889 → 연속 64 구간 마스크 평균) — 오프라인 캐시·온라인 서버 공용
  center_lanes(map_info, world2lidar)         : GT 지도(b2d_map_infos.pkl) 'Center' 차선 → 라이다 좌표 선분(+진행 방향)
  lane_dist(pts, segs)                         : 점 → 가장 가까운 중심선 거리·그 선분 방향
  offroad_label(...)                           : 모드별 차로 밖 라벨(spat_2m 경로점, GT 도 차로 밖인 점은 제외 — ST-P3 충돌과 같은 원칙)
  rescore_speed_offline(...)                   : plan_decoder.rescore 그대로 불러 후보 모드마다 rescore_speed all_col(정지 강제)·실제 PID 종방향 궤적 재현
  metrics(L2, COL, sel)                        : 평가기 L2 avg(누적 1/2/3 s 평균의 평균)·충돌 avg
좌표: 계획 출력·GT·지도 모두 라이다 좌표(+x 오른쪽, +y 전방).
"""
import numpy as np


def _blas_selftest():
    """12-02 확인: 이 서버의 OpenBLAS 는 OPENBLAS_CORETYPE=SkylakeX 없이 (4×4)@(4×N) 같은 행렬곱을 틀리게 낸다(최대 오차 16, 지도 좌표 변환 61 m 어긋남).
    조용히 틀린 값을 쓰지 않도록 import 때 einsum(BLAS 미사용)과 대조하고 어긋나면 멈춘다."""
    r = np.random.default_rng(0)
    A = r.normal(size=(4, 4)); H = r.normal(size=(5000, 4)); X = r.normal(size=(64, 1536))
    e1 = np.abs(A @ H.T - np.einsum("ij,nj->in", A, H)).max()
    e2 = np.abs(X @ X.T - np.einsum("ik,jk->ij", X, X)).max()
    if e1 > 1e-9 or e2 > 1e-6:
        raise RuntimeError(f"BLAS 행렬곱 오류(오차 {e1:.3g}/{e2:.3g}) — OPENBLAS_CORETYPE=SkylakeX 로 실행할 것")


_blas_selftest()

FOLDERS = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
LENS = dict(context=1889, detection=168, tracking=40, motion=240, map=68, plan=13, action=8)   # B2D 캐시 실측(nuScenes context 1,832 와 다름)
NCTX = 64
NTOK = NCTX + sum(LENS[f] for f in FOLDERS[1:])          # 601
SEG = np.cumsum([0] + [NCTX if f == "context" else LENS[f] for f in FOLDERS])
D_OFF = 2.0            # 중심선에서 이 거리(m) 넘으면 차로 밖(차로 폭 ≈ 3.5 m 의 절반 + 여유) — 사전 등록 고정, 1.75·2.5 는 민감도 보고만
GO_DIST = 3.0          # GT 3 s 이동 ≥ 3 m = '길이 비어 있어 진행해야 함'(stop-when-free 분모)
STOP_DISP = 0.3        # PID 종방향 궤적(plan_speed_5hz, 1.2 s) 끝 이동 < 0.3 m 또는 all_col 영 궤적 = 정지
SCORE_THRESH = 0.15    # plan_decoder.rescore 기본 score_thresh(이보다 낮은 검출은 rescore 에서 1e6 으로 밀려 무시됨)
# 평가기 L2 avg = (cum1s + cum2s + cum3s)/3, cum_j = 시점 0..2j-1 평균 → 시점 가중치(nuScenes head.py WT 와 같음)
WT = np.array([(1 / 3) * ((t <= 1) / 2 + (t <= 3) / 4 + (t <= 5) / 6) for t in range(6)])


def teacher_tokens(h, m):
    """h[f] (L_f, 1536) float, m[f] (L_f,) → (601, 1536) float32. 모양·마스크·유한성 어긋나면 예외(건너뛰지 않음)."""
    out = []
    for f in FOLDERS:
        x = np.asarray(h[f], np.float32); w = np.asarray(m[f], np.float32)
        if x.shape != (LENS[f], 1536) or w.shape != (LENS[f],):
            raise RuntimeError(f"{f}: 모양 {x.shape}/{w.shape} (기대 {LENS[f]})")
        if f == "context":
            b = np.linspace(0, LENS[f], NCTX + 1).astype(int)
            c = []
            for k in range(NCTX):
                ww = w[b[k]:b[k + 1]]
                if ww.sum() <= 0:
                    raise RuntimeError(f"context 구간 {k} 마스크 0")
                c.append((x[b[k]:b[k + 1]] * ww[:, None]).sum(0) / ww.sum())
            x = np.stack(c)
        elif w.min() <= 0:
            raise RuntimeError(f"{f}: 마스크 0 토큰")
        if not np.isfinite(x).all():
            raise RuntimeError(f"{f}: 비유한")
        out.append(x)
    return np.concatenate(out).astype(np.float32)


def split_online(qwen_hidden, qwen_mask, qwen_type):
    """온라인 교사 출력 (L,1536)·(L,)·(L,) 폴더 번호 0..6 → (h, m) dict (teacher_tokens 입력)"""
    h, m = {}, {}
    for k, f in enumerate(FOLDERS):
        sel = qwen_type == k
        h[f] = qwen_hidden[sel]; m[f] = qwen_mask[sel]
    return h, m


def center_lanes(map_info, world2lidar, ego_xy, max_distance=60.0):
    """GT 'Center' 차선(진행 방향 순서 점열) → 라이다 좌표 선분 (S, 2, 2). get_map_info 와 같은 좌표 변환(world2lidar @ [x,y,z,1])."""
    segs = []
    for pts, typ in zip(map_info["lane_points"], map_info["lane_types"]):
        if typ != "Center":
            continue
        p = np.asarray(pts, np.float64)
        if len(p) < 2 or np.linalg.norm(p[:, :2] - ego_xy, axis=1).min() > max_distance:
            continue
        q = (world2lidar @ np.concatenate([p[:, :3], np.ones((len(p), 1))], 1).T).T[:, :2]
        segs.append(np.stack([q[:-1], q[1:]], 1))
    return np.concatenate(segs) if segs else np.zeros((0, 2, 2))


def lane_dist(pts, segs):
    """pts (..., 2), segs (S, 2, 2) → (거리 (...), 가장 가까운 선분 단위 방향 (..., 2)). 선분 0 개면 거리 inf."""
    P = np.asarray(pts, np.float64)
    if len(segs) == 0:
        return np.full(P.shape[:-1], np.inf), np.zeros(P.shape)
    a, b = segs[:, 0], segs[:, 1]
    d = b - a; L2 = np.maximum((d ** 2).sum(-1), 1e-12)
    flat = P.reshape(-1, 2)
    t = np.clip(((flat[:, None] - a[None]) * d[None]).sum(-1) / L2[None], 0, 1)
    proj = a[None] + t[..., None] * d[None]
    dist = np.linalg.norm(flat[:, None] - proj, axis=-1)
    j = dist.argmin(1)
    u = d[j] / np.sqrt(L2[j])[:, None]
    return dist[np.arange(len(flat)), j].reshape(P.shape[:-1]), u.reshape(P.shape)


def resample_spat2m(traj, step=2.0, n_out=6):
    """원점에서 경로 거리 2k m 점(선형 보간). 경로 길이를 넘는 점은 NaN(라벨에서 제외) — GT 공간 경로용."""
    p = np.concatenate([np.zeros((1, 2)), np.asarray(traj, np.float64)], 0)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    out = np.full((n_out, 2), np.nan)
    for k in range(n_out):
        tgt = step * (k + 1)
        if tgt <= s[-1]:
            out[k] = [np.interp(tgt, s, p[:, 0]), np.interp(tgt, s, p[:, 1])]
    return out


def offroad_label(spat_modes, gt_2hz, segs, d_off=D_OFF):
    """spat_modes (M, 6, 2) 공간 경로점(PID 조향 입력 plan_spat_2m 과 같은 묶음), gt_2hz (6, 2) 누적.
    반환 off (M,) bool = GT 공간 경로가 닿는 거리 안, GT 점이 차로 안인 경로점 중 하나라도 중심선 거리 > d_off,
         dmin (M, 6) 거리(진단), valid (6,) 라벨에 쓴 경로점."""
    g = resample_spat2m(gt_2hz)
    valid = ~np.isnan(g[:, 0])
    if valid.any():
        gd, _ = lane_dist(g[valid], segs)
        vv = valid.copy(); vv[valid] = gd <= d_off
        valid = vv
    dm, _ = lane_dist(spat_modes, segs)
    off = ((dm > d_off) & valid[None]).any(1)
    return off, dm, valid


def wrongway_diag(spat_modes, segs, d_off=D_OFF):
    """진단(관문 아님): 경로 진행 방향과 가장 가까운 중심선 방향의 내적 < −0.5 (반대 차로) 인 경로점이 있는 모드."""
    p = np.concatenate([np.zeros((spat_modes.shape[0], 1, 2)), spat_modes], 1)
    hd = np.diff(p, axis=1); n = np.linalg.norm(hd, axis=-1, keepdims=True)
    dm, u = lane_dist(spat_modes, segs)
    dot = (hd / np.maximum(n, 1e-6) * u).sum(-1)
    return ((dot < -0.5) & (n[..., 0] > 0.5) & (dm <= d_off)).any(1)


class _PD:
    """plan_decoder.rescore 를 그대로 부르기 위한 최소 self(값은 기록 meta 의 배포 decoder 속성)."""

    def __init__(self, meta):
        self.rescore_ego_offset = float(meta["rescore_ego_offset"]); self.ego_size = list(meta["ego_size"])
        self.ego_start_yaw = float(meta["ego_start_yaw"]); self.ego_fut_ts = int(meta["ego_fut_ts"]); self.ego_fut_mode = int(meta["ego_fut_mode"])


def rescore_speed_offline(meta, speed5_reg, speed5_cls, det, conf, mcls, mreg, modes=None):
    """배포 decode 의 rescore_speed(speed_refer temp 5hz) 를 후보 모드마다 재현. plan_decoder.rescore 원 함수 사용(수정 없음).
    speed5_reg (3, M, 6, 2) 속도 구간 3 개(5hz) 누적 궤적, speed5_cls (3, M) select 전 점수, det (A, 11) conf (A,) mcls (A, K) mreg (A, K, T, 2) 누적
    (A = 검출 확신도 ≥ 0.15 만 — rescore 가 그 아래를 1e6 으로 밀어 무시하므로 같은 결과; 기록에서 배포 모드 all_col·plan_speed_5hz 비트 대조로 확인).
    반환 all_col (M,) bool, driven (M, 6, 2) = 실제 PID 종방향 입력(plan_speed_5hz: 재채점 점수 argmax 구간 × (1 − all_col))."""
    import torch
    from projects.mmdet3d_plugin.models.head.motion_planning.plan_decoder import SparsePlanDecoder as _C
    pd = _PD(meta)
    M = speed5_reg.shape[1]
    modes = np.arange(M) if modes is None else np.asarray(modes)
    det_t = torch.as_tensor(det, dtype=torch.float32)[None]; conf_t = torch.as_tensor(conf, dtype=torch.float32)[None]
    mc = torch.as_tensor(mcls, dtype=torch.float32)[None]; mr = torch.as_tensor(mreg, dtype=torch.float32)[None][:, :, :, [0, 1]]
    allc = np.zeros(len(modes), bool); drv = np.zeros((len(modes), 6, 2), np.float32)
    for k, m in enumerate(modes):
        reg = torch.as_tensor(speed5_reg[:, m], dtype=torch.float32)           # (3, 6, 2)
        cls = torch.as_tensor(speed5_cls[:, m], dtype=torch.float32)[None]     # (1, 3)
        if det_t.shape[1] == 0:
            sc, ac = cls, torch.zeros(1, dtype=torch.bool)
        else:
            sc, ac = _C.rescore(pd, cls, reg[None][:, :, [2, 5]], mc, mr, det_t, conf_t, ego_fut_ts=2, ego_fut_mode=3)
        allc[k] = bool(ac[0])
        drv[k] = (reg[int(torch.argmax(sc))] * (1 - ac.float())).numpy()
    return allc, drv


def stopped(driven, all_col):
    return all_col | (np.linalg.norm(driven[..., -1, :], axis=-1) < STOP_DISP)


def metrics(L2, COL, sel):
    """L2 (n, M, 6) 시점별, COL (n, M, 6) → (L2 avg, col avg) 평가기 정의"""
    ar = np.arange(len(sel))
    l2 = L2[ar, sel].mean(0); col = COL[ar, sel].astype(np.float64).mean(0)
    cum = lambda v: (v[:2].mean() + v[:4].mean() + v[:6].mean()) / 3
    return float(cum(l2)), float(cum(col))


def rates(OFF, STOP, GO, sel):
    """차로 밖 비율, stop-when-free 비율(GO 표본 중 고른 모드가 정지), 전체 대비 stop-when-free"""
    ar = np.arange(len(sel))
    off = float(OFF[ar, sel].mean())
    swf = float((STOP[ar, sel] & GO).sum() / max(GO.sum(), 1))
    return off, swf
