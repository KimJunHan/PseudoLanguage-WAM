# 수정(2026-12-02): 사용자 결정(12-02) "후보 재채점을 세 데이터셋 모두 Gaussian splat 점유로 통일" — 새 파일(기존 소스 무수정).
#   세 데이터셋(nuScenes·NAVSIM·B2D)이 함께 쓰는 단 하나의 splat 재채점 구현(순수 함수, 학습 매개변수 없음).
#   식은 SparsePlanDecoder.rescore_splat(models/head/motion_planning/plan_decoder.py, nuScenes 채택본)과 연산 순서까지 같다
#   (비트 동일성 검사 tools/splat_unify/parity.py). 원 메서드는 실행 중 체인과 기존 기록 재현을 위해 그대로 둔다.
#   원 메서드와 다른 점은 하나: 시간 간격 dt 를 anchor_refer 문자열에서 읽지 않고 인자로 받는다
#   (B2D anchor_refer = ("spat","2m") 이라 원 메서드는 float("2m") 에서 실패한다. 후보 묶음 ("temp","2hz") 에서 dt = 0.5 s).
#
# 매개변수 구분 (문서 docs/splat_unify_20261202.md §1):
#   공유 상수(세 데이터셋 같은 값, 데이터셋별 조정 금지) — SHARED 아래.
#     sigma_v 0.0  : nuScenes 세 시드 모두 train 분할에서 0.0 선택(results/eval_prevfinal_m{0,1,2}_ema_det_sel/splat_rescore_trainsel).
#     penalty 1.0  : nuScenes train 선택 1.0 / 0.5 / 1.0 (시드 0·2 = 1.0, 시드 1 = 0.5). 공유 값은 1.0
#                    (다수·시드 0·정의상 log(모드 확률 × 무충돌 확률)). nuScenes 배포는 기록된 시드별 값을 그대로 유지한다(재선택 없음).
#     score_thresh 0.15 · static_dis_thresh 0.5 · dim_scale 1.1 : 원 box 재채점과 같은 값(HiP-AD/SparseDrive 원값).
#   데이터 정의(좌표계·차량 제원·자료 주기, 고를 값이 아님) — 호출자가 데이터셋 config 에서 넘긴다.
#     ego_size [l, w, h], ego_start_yaw(전진축: nuScenes·B2D π/2, NAVSIM 0), ego_offset(궤적 원점 → 자차 박스 중심 전방 거리:
#     nuScenes 0.5, NAVSIM 1.461, B2D 0.384), dt(후보 묶음 주기: 세 곳 모두 2 Hz → 0.5 s), T(시점 수: 6 / 8 / 6).
import importlib
import sys

import torch

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
_gs = importlib.import_module(_base + ".models.common.gaussian_splat")
_b3 = importlib.import_module(_base + ".models.common.box3d")
box_cov, traj_yaw, splat_collision_prob = _gs.box_cov, _gs.traj_yaw, _gs.splat_collision_prob
W, L, SIN_YAW, COS_YAW = _b3.W, _b3.L, _b3.SIN_YAW, _b3.COS_YAW

SHARED = dict(sigma_v=0.0, penalty=1.0, score_thresh=0.15, static_dis_thresh=0.5, dim_scale=1.1)


def hz_to_dt(group):
    """후보 묶음 이름 ("temp", "2hz") → dt(s). 시간 앵커가 아니면 오류(조용한 기본값 없음)."""
    if group[0] != "temp" or not str(group[1]).lower().endswith("hz"):
        raise ValueError(f"splat 후보 묶음은 시간 앵커(temp, <n>hz)여야 한다: {group}")
    return 1.0 / float(str(group[1]).lower().replace("hz", ""))


def splat_occupancy(plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, *, ego_size, ego_start_yaw, ego_offset, dt,
                    sigma_v, score_thresh=0.15, static_dis_thresh=0.5, dim_scale=1.1):
    """선택적 splat 점유. plan_reg (bs, M, T, 2) 누적 궤적, motion_cls (bs, A, K) sigmoid, motion_reg (bs, A, K, Tm, 2) 누적 변위,
    det_anchors (bs, A, 11), det_confidence (bs, A). 반환 (Pm (bs, M) = max_t P, P (bs, M, T)). 계산은 float32."""
    plan_reg, motion_cls, motion_reg = plan_reg.float(), motion_cls.float(), motion_reg.float()
    det_anchors, det_confidence = det_anchors.float(), det_confidence.float()
    bs, M, T, _ = plan_reg.shape
    zeros = plan_reg.new_zeros(bs, M, 1, 2)
    ego_cat = torch.cat([zeros, plan_reg], dim=-2)
    ego_yaw = traj_yaw(ego_cat, float(ego_start_yaw), static_dis_thresh)[..., 1:]
    off = float(ego_offset)
    ego_xy = plan_reg + off * torch.stack([torch.cos(ego_yaw), torch.sin(ego_yaw)], -1)
    ego_cov = box_cov(ego_size[0] * dim_scale, ego_size[1] * dim_scale, ego_yaw)

    mreg = motion_reg[..., :T, :]
    mcat = torch.cat([mreg.new_zeros(mreg.shape[:-2] + (1, 2)), mreg], dim=-2) + det_anchors[:, :, None, None, :2]
    box_yaw = torch.atan2(det_anchors[..., SIN_YAW], det_anchors[..., COS_YAW])
    ag_yaw = traj_yaw(mcat, box_yaw[..., None], static_dis_thresh)[..., 1:]
    dims = det_anchors[..., [W, L]].clamp(max=5.0).exp()
    ag_cov = box_cov(dims[..., 0, None, None], dims[..., 1, None, None], ag_yaw)
    valid = (det_confidence >= score_thresh).to(plan_reg.dtype)
    p = motion_cls / motion_cls.sum(-1, keepdim=True).clamp_min(1e-12)
    w = (det_confidence * valid)[..., None] * p
    w = w[..., None].expand(-1, -1, -1, T)
    sig = float(sigma_v) * float(dt) * torch.arange(1, T + 1, dtype=plan_reg.dtype, device=plan_reg.device)
    P = splat_collision_prob(ego_xy, ego_cov, mcat[..., 1:, :], ag_cov, w, sig)
    return P.max(-1).values, P


def splat_score(plan_cls, Pm, penalty):
    """순위 점수 s_m = log σ(z_m) + λ log(1 − P_m) (원 rescore_splat 과 같은 식)."""
    return torch.nn.functional.logsigmoid(plan_cls.float()) + float(penalty) * torch.log((1.0 - Pm).clamp_min(1e-6))
