# 신규(2026-12-02): 교사 생성 Gaussian 장면 + 미래 예측(TGF, docs/teacher_gaussian_perception_meanflow_20261202.md).
#   교사(Qwen2-VL-2B) 답의 거리·기하(보정 위치 obj_xy_cal, 크기 L·W, 방위, 확신도 obj_conf, 텍스트 속력·속도, 1/2/3 s 변위 답)로
#   물체 Gaussian 을 만들고, 시각 t ∈ [0, 3+] s 의 미래 상태를 교사 자신의 답으로 전파한다.
#     mode "D"  : 평균 μ(t) = 구간 선형(매듭 t = 0, 1, 2, 3 s: obj_xy_cal + 교사 변위 답 dx_t), 3 s 뒤는 마지막 구간 기울기로 외삽.
#                 변위 답이 'na' 인 칸은 텍스트 속도 등속(CV)으로 채움.
#     mode "CV" : μ(t) = obj_xy_cal + v_text·t (GGS-R·teacher_splat_diff 와 같은 식).
#     공분산 Σ(t) = Σ_0(상자 + 교사 거리 오차/확신도, ggs_field 와 같음) + (g·t)² I, g = 보정 sig_fut(이동) / 0.25 m/s(정지).
#     불투명도 α = obj_conf. 지도 Gaussian 은 시간 불변(ggs_field 지도 칸 그대로).
#   어떤 모드를 쓸지는 train 정확도(disp_accuracy.py 결과)로 사전 등록 문서에 고정한다.
#   다른 에이전트(tools/teacher_splat_diff, 무수정)가 import 할 함수: nusc_future_field(tokens, mode) → dict,
#     future_means(fld, tau) / future_cov(fld, tau) (torch 또는 numpy, tau 스칼라 또는 (T,) 배열).
#   기존 소스 무수정(ggs_field 는 import 만).
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.nusc_ggs_rerank import ggs_field as GF  # noqa: E402

KNOT_T = np.array([0.0, 1.0, 2.0, 3.0])
# 교사 기하 교체 가능(12-02 19시 사용자: 개선된 교사 답이 오면 npz 경로만 바꿔 P1/P3 재선별) — 같은 키 형식의 npz·보정 json.
GEOM = os.environ.get("TGF_TEACHER_GEOM", GF.GEOM)
CALIB = os.environ.get("TGF_TEACHER_CALIB", GF.CALIB)
EGO_L, EGO_W, EGO_FWD = GF.EGO_L, GF.EGO_W, GF.EGO_FWD


def nusc_future_field(tokens, mode, geom_path=None, calib_path=None):
    """tokens 순서의 교사 물체 Gaussian(8 칸) + 미래 매듭. 반환 numpy dict:
    knots (n,8,4,2) 시각 0/1/2/3 s 평균, cov0 (n,8,2,2), grow (n,8), op (n,8), valid (n,8), cls (n,8), size (n,8,2), heading (n,8,2), hd_ok (n,8)."""
    assert mode in ("D", "CV"), mode
    geom_path = geom_path or GEOM
    calib_path = calib_path or CALIB
    f = GF.teacher_field(list(tokens), geom_path, calib_path)      # 앞→뒤 정렬된 20 칸(물체 + 지도)
    g = np.load(geom_path)
    pos = {t: i for i, t in enumerate(g["tokens"])}
    ix = np.array([pos[t] for t in tokens])
    obj = g["obj"][ix].astype(np.float64)                          # [x,y,L,W,cos,sin,speed,dx1,dy1,dx2,dy2,dx3,dy3]
    n = len(ix)
    # ggs_field 의 물체 칸(slot < 8)을 원래 칸 순서로 되돌린다
    o = np.zeros((n, GF.K_OBJ), np.int64)
    for i in range(n):
        k = np.where(f["slot"][i] < GF.K_OBJ)[0]
        assert len(k) == GF.K_OBJ
        o[i, f["slot"][i, k]] = k
    tk = lambda x: np.take_along_axis(x, o.reshape(o.shape + (1,) * (x.ndim - 2)), 1)  # noqa: E731
    mean0, vel, cov0, grow, op, valid, kind = (tk(f[k]) for k in ("mean0", "vel", "cov0", "grow", "op", "valid", "kind"))
    knots = np.zeros((n, GF.K_OBJ, 4, 2))
    knots[:, :, 0] = mean0
    disp = obj[..., 7:13].reshape(n, GF.K_OBJ, 3, 2)
    for s in (1, 2, 3):
        cv = mean0 + vel * s
        if mode == "D":
            d = disp[:, :, s - 1]
            ok = np.isfinite(d).all(-1)
            knots[:, :, s] = np.where(ok[..., None], mean0 + np.nan_to_num(d), cv)
        else:
            knots[:, :, s] = cv
    knots[~valid] = 0
    if not np.isfinite(knots).all():
        raise RuntimeError("미래 매듭 비유한")
    return dict(knots=knots.astype(np.float32), cov0=cov0.astype(np.float32), grow=grow.astype(np.float32),
                op=op.astype(np.float32), valid=valid, cls=kind.astype(np.int64),
                size=np.stack([np.maximum(obj[..., 2], 0.1), np.maximum(obj[..., 3], 0.1)], -1).astype(np.float32),
                heading=obj[..., 4:6].astype(np.float32), mode=np.array(mode))


def _lib(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return torch
    except ImportError:
        pass
    return np


def future_means(knots, tau):
    """knots (..., 4, 2), tau (T,) 초 → (..., T, 2). 구간 선형, 3 s 뒤는 마지막 구간 외삽, 0 앞은 0 s 값."""
    L = _lib(knots)
    tau = L.as_tensor(tau, dtype=knots.dtype, device=knots.device) if L is not np else np.asarray(tau, dtype=knots.dtype)
    tau = tau.reshape(-1)
    tc = tau.clamp(min=0) if L is not np else np.clip(tau, 0, None)
    seg = (tc.floor().long().clamp(max=2)) if L is not np else np.minimum(np.floor(tc).astype(np.int64), 2)
    frac = tc - seg.to(knots.dtype) if L is not np else tc - seg
    a = knots[..., seg, :]                       # (..., T, 2)
    b = knots[..., seg + 1, :]
    return a + (b - a) * frac[:, None]


def future_cov(cov0, grow, tau):
    """cov0 (..., 2, 2), grow (...), tau (T,) → (..., T, 2, 2) = Σ_0 + (g·τ)² I."""
    L = _lib(cov0)
    if L is np:
        tau = np.asarray(tau, dtype=cov0.dtype).reshape(-1)
        eye = np.eye(2, dtype=cov0.dtype)
    else:
        tau = L.as_tensor(tau, dtype=cov0.dtype, device=cov0.device).reshape(-1)
        eye = L.eye(2, dtype=cov0.dtype, device=cov0.device)
    gt = (grow[..., None] * tau) ** 2                                  # (..., T)
    return cov0[..., None, :, :] + gt[..., None, None] * eye


def ego_occupancy(traj, fld, tau, alpha_max=0.99):
    """traj (B, M, T, 2) 후보 경로점(라이다, 누적), fld = nusc_future_field 를 torch 로 옮긴 dict(행 B 개),
    tau (T,) 경로점 시각. 반환 A (B, M, T) = 시각 일치 교사 미래 Gaussian 의 자차 상자 누적 불투명도 1 − Π_k(1 − w_k),
    w_k = min(α_k exp(−½ dᵀ(Σ_k(τ) + Σ_ego)⁻¹ d), α_max)·valid_k (ggs_field.render_weights 마지막 탐침과 같은 식)."""
    import torch
    B, M, T, _ = traj.shape
    prev = torch.cat([torch.zeros_like(traj[:, :, :1]), traj[:, :, :-1]], 2)
    d = traj - prev
    nr = d.norm(dim=-1, keepdim=True)
    fb = torch.tensor([0.0, 1.0], device=traj.device, dtype=traj.dtype)
    hd = torch.where(nr > 0.1, d / nr.clamp_min(1e-6), fb)
    ctr = traj + EGO_FWD * hd                                           # (B,M,T,2)
    mu = future_means(fld["knots"].to(traj.dtype), tau)                 # (B,K,T,2)
    C = future_cov(fld["cov0"].to(traj.dtype), fld["grow"].to(traj.dtype), tau)   # (B,K,T,2,2)
    u = hd; v = torch.stack([-hd[..., 1], hd[..., 0]], -1)
    ce = (EGO_L ** 2 / 12) * u[..., :, None] * u[..., None, :] + (EGO_W ** 2 / 12) * v[..., :, None] * v[..., None, :]  # (B,M,T,2,2)
    Ct = C.permute(0, 2, 1, 3, 4)[:, None] + ce[:, :, :, None]          # (B,M,T,K,2,2)
    dd = ctr[:, :, :, None, :] - mu.permute(0, 2, 1, 3)[:, None]        # (B,M,T,K,2)
    a, b, c = Ct[..., 0, 0], Ct[..., 0, 1], Ct[..., 1, 1]
    det = (a * c - b * b).clamp_min(1e-9)
    m = (c * dd[..., 0] ** 2 - 2 * b * dd[..., 0] * dd[..., 1] + a * dd[..., 1] ** 2) / det
    w = (fld["op"][:, None, None].to(traj.dtype) * torch.exp(-0.5 * m)).clamp(max=alpha_max) * fld["valid"][:, None, None].to(traj.dtype)
    return 1.0 - torch.prod(1.0 - w, -1)


def take(fld, rows):
    return {k: (v[rows] if getattr(v, "ndim", 0) > 0 else v) for k, v in fld.items()}


def to_torch(fld, dev="cpu"):
    import torch
    return {k: torch.as_tensor(v, device=dev) for k, v in fld.items() if k != "mode"}


def empty_like(fld):
    out = {k: (np.zeros_like(v) if getattr(v, "ndim", 0) > 0 else v) for k, v in fld.items()}
    out["cov0"][:] = np.eye(2, dtype=np.float32)
    return out
