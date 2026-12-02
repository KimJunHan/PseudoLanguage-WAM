# 수정(2026-11-25): 사용자 지시 "언어 세계 모델 확장 — (3) 확산 계획기 결합" — 새 파일(순수 함수, 매개변수 없음, 기본 끔).
#   교사(VLM) 답의 물체 칸(현재 위치·크기·진행 방위·1/2/3 s 누적 변위)을 계획 시점마다 시간 색인 Gaussian 충돌 핵으로 만든다.
#   gaussian_splat.py 의 식 (1)~(3)(균등 박스 공분산, trace 최소 Minkowski 합, 불확실성 적분 핵)을 그대로 쓰고, 다른 점은 둘뿐이다.
#     ① 위치 불확실성 σ_a(t) 가 물체마다 다르다(교사가 '이동'/'정지'라 쓴 칸별로 train 나머지에서 잰 오차 통계 — 관문 평가 집합 밖).
#        gaussian_splat.splat_collision_prob 은 시점별 공통 σ_u(t) 만 받으므로, 같은 식을 물체별 σ 로 여기서 계산한다.
#     ② 가중치 = 교사 칸의 존재 확률 c_T(클래스별 정밀도@2 m, train 나머지에서 잼). 모드는 1 개(교사 답은 결정적 1 궤적).
#   시점 보간: 교사 변위는 0/1/2/3 s 에만 있다 → 계획 시점 t(0.5 s 간격)는 0,1,2,3 s 사이 선형 보간(위치), 분산도 선형 보간.
#   진행 방위(박스 yaw): 0 s = 교사 진행 방위 구간 중심(콘 <na> 는 0 — 크기가 작아 거의 등방), 이후 = gaussian_splat.traj_yaw 규칙.
#   (b) 유도(guidance): log(1 − P_T) 의 궤적 기울기로 후보 궤적을 민다 — 이 계획기는 추론 때 반복 잡음 제거가 없고(잘린 확산 1 회 복원),
#       유도는 "잡음 앵커 x_t" 또는 "복원 뒤 후보"에 한 번 적용하는 형태만 가능하다. 함수만 두고 배선은 관문 통과 뒤(문서 §5.4).
import math

import torch

from .gaussian_splat import box_cov, inv2x2, minkowski_cov, traj_yaw, union_prob

__all__ = ["interp_teacher_track", "teacher_agent_gaussians", "teacher_collision_prob", "novel_mask", "teacher_guidance_step",
           "sigma_table_from_stats"]

TEACHER_TIMES = (0.0, 1.0, 2.0, 3.0)


def _quad(d, inv):
    return (d[..., 0] * (inv[..., 0, 0] * d[..., 0] + inv[..., 0, 1] * d[..., 1])
            + d[..., 1] * (inv[..., 1, 0] * d[..., 0] + inv[..., 1, 1] * d[..., 1]))


def _interp_knots(knots_t, vals, t):
    """vals (..., 4, D) 를 knots_t(4,) 에서 t (T,) 로 선형 보간(범위 밖은 오류 — 외삽하지 않는다). 반환 (..., T, D)."""
    kt = torch.as_tensor(knots_t, dtype=vals.dtype, device=vals.device)
    t = torch.as_tensor(t, dtype=vals.dtype, device=vals.device)
    if bool((t < kt[0]).any()) or bool((t > kt[-1] + 1e-6).any()):
        raise ValueError(f"보간 시점 {t.tolist()} 이 교사 시점 범위 [{float(kt[0])}, {float(kt[-1])}] 밖")
    idx = torch.searchsorted(kt, t.clamp(max=float(kt[-1])), right=True).clamp(1, len(kt) - 1)
    t0, t1 = kt[idx - 1], kt[idx]
    w = ((t - t0) / (t1 - t0))[:, None]
    return vals[..., idx - 1, :] * (1 - w) + vals[..., idx, :] * w


def interp_teacher_track(xy, fut, t):
    """xy (..., 2) 현재 중심, fut (..., 3, 2) 1/2/3 s 누적 변위, t (T,) 초. 반환 중심 (..., T, 2)."""
    knots = torch.cat([xy[..., None, :], xy[..., None, :] + fut], -2)          # (..., 4, 2)
    return _interp_knots(TEACHER_TIMES, knots, t)


def sigma_table_from_stats(stats):
    """teacher_error_stats_trainrest.json 의 pos_error → {'mov': [σ0..σ3], 'sta': [...]} (축별 표준편차, m)."""
    out = {}
    for mv in ("mov", "sta"):
        out[mv] = [float(stats["pos_error"][f"{mv}_t{k}"]["sigma_axis"]) for k in range(4)]
    return out


def teacher_agent_gaussians(xy, fut, length, width, head_cs, moving, t, sigma_tab, static_dis_thresh=0.5):
    """교사 칸 A 개 → 계획 시점 T 의 Gaussian.
    xy (B, A, 2), fut (B, A, 3, 2), length/width (B, A), head_cs (B, A, 2) = (cos, sin) 진행 방위(콘 = 0,0),
    moving (B, A) bool(교사 운동 칸), t (T,) 초(> 0), sigma_tab = {'mov': [4], 'sta': [4]}.
    반환 mu (B, A, T, 2), cov (B, A, T, 2, 2) 박스 균등 공분산, sig (B, A, T) 위치 표준편차."""
    mu = interp_teacher_track(xy, fut, t)                                      # (B, A, T, 2)
    yaw0 = torch.atan2(head_cs[..., 1], head_cs[..., 0])
    yaw0 = torch.where((head_cs.abs().sum(-1) > 0), yaw0, torch.zeros_like(yaw0))
    full = torch.cat([xy[..., None, :], mu], -2)                               # (B, A, T+1, 2)
    yaw = traj_yaw(full, yaw0, static_dis_thresh)[..., 1:]          # (B, A, T)
    cov = box_cov(length[..., None], width[..., None], yaw)
    var_k = {mv: torch.tensor([s * s for s in sigma_tab[mv]], dtype=xy.dtype, device=xy.device)[:, None]
             for mv in ("mov", "sta")}                                         # (4, 1)
    vm = _interp_knots(TEACHER_TIMES, var_k["mov"], t)[..., 0]                  # (T,)
    vs = _interp_knots(TEACHER_TIMES, var_k["sta"], t)[..., 0]
    var = torch.where(moving[..., None], vm, vs)                               # (B, A, T)
    return mu, cov, var.clamp_min(0.0).sqrt()


def teacher_collision_prob(ego_xy, ego_cov, mu, cov, sig, w):
    """gaussian_splat.splat_collision_prob 과 같은 핵(식 (3)) — 물체별 σ.
    ego_xy (B, M, T, 2), ego_cov (B, M, T, 2, 2), mu (B, A, T, 2), cov (B, A, T, 2, 2), sig (B, A, T), w (B, A) ∈ [0, 1].
    반환 P (B, M, T) = 1 − Π_a (1 − w_a g_amt)."""
    sc = minkowski_cov(ego_cov[:, :, None], cov[:, None])                      # (B, M, A, T, 2, 2)
    eye = torch.eye(2, dtype=sc.dtype, device=sc.device)
    st = sc + (sig * sig)[:, None, ..., None, None] * eye
    _, det_c = inv2x2(sc)
    inv_t, det_t = inv2x2(st)
    d = ego_xy[:, :, None] - mu[:, None]                                       # (B, M, A, T, 2)
    g = (det_c / det_t).sqrt() * torch.exp(-0.5 * _quad(d, inv_t))
    pa = (w[:, None, :, None] * g).clamp(0.0, 1.0)                             # (B, M, A, T)
    return union_prob(pa, dim=2)


def novel_mask(t_xy, t_valid, det_xy, det_conf, score_thresh=0.15, radius=2.0):
    """교사 칸 중 학생 검출(확신도 ≥ score_thresh)이 radius 안에 없는 칸(= 교사만 본 물체). t_xy (B, A, 2), det_xy (B, N, 2)."""
    d = torch.linalg.norm(t_xy[:, :, None] - det_xy[:, None], dim=-1)          # (B, A, N)
    near = ((d <= radius) & (det_conf[:, None] >= score_thresh)).any(-1)
    return t_valid & ~near


def teacher_guidance_step(traj, ego_cov_fn, mu, cov, sig, w, eta, max_step=None, ego_offset=0.0, start_yaw=math.pi / 2,
                          static_dis_thresh=0.5):
    """(b) 유도 한 걸음: traj (B, M, T, 2) 계획 경유점 후보를 ∇ log(1 − max_t P) 방향으로 eta 만큼 민다.
    ego_cov_fn(yaw) → (B, M, T, 2, 2) 자차 박스 공분산.
    수정(2026-11-25): 검토 B — (i) 정지·반복 경유점에서 traj_yaw 의 atan2(0,0) 역전파가 NaN → 진행 방위·자차 공분산은 떼어낸(detach) 경로로
      계산하고 기울기는 위치로만 흐르게 한다(방위 고정 1 차 근사). (ii) 재채점과 같은 자차 상자 중심(전방 ego_offset, rescore_ego_offset)을 쓴다.
    max_step: 시점별 이동량 상한(m). None 이면 상한 없음. 상한을 쓰면 그 값은 train 에서 고른다(문서 §5.4).
    반환 (새 traj, P_max (B, M)) — float32 자동 미분."""
    x = traj.detach().float().requires_grad_(True)
    with torch.no_grad():
        cat = torch.cat([x.new_zeros(x.shape[:-2] + (1, 2)), x.detach()], -2)
        yaw = traj_yaw(cat, start_yaw, static_dis_thresh)[..., 1:]
        ecov = ego_cov_fn(yaw)
        off = ego_offset * torch.stack([torch.cos(yaw), torch.sin(yaw)], -1)
    with torch.enable_grad():
        P = teacher_collision_prob(x + off, ecov, mu.float(), cov.float(), sig.float(), w.float())
        pm = P.max(-1).values
        obj = torch.log((1.0 - pm).clamp_min(1e-6)).sum()
        (g,) = torch.autograd.grad(obj, x)
    if not bool(torch.isfinite(g).all()):
        raise FloatingPointError("유도 기울기에 비유한 값 — 입력 확인(조용히 넘기지 않음)")
    step = eta * g
    if max_step is not None:
        n = step.norm(dim=-1, keepdim=True)
        step = step * (max_step / n.clamp_min(max_step))   # 길이가 max_step 보다 길면 그 길이로(방향 보존)
    return (x + step).detach().to(traj.dtype), pm.detach()
