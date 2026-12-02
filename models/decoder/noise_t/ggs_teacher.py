# 신규(2026-12-01): 사용자 결정 "Generative Gaussian Splatting(GGS, Schwarz et al., arXiv 2503.13272) 개념을 실제로 모델에 도입" —
#   설계 문서 docs/ggs_planner_design_20261201.md. 기존 소스는 고치지 않는다(새 파일 + 새 등록 모듈 tools/ggs_teacher_register.py).
#   기존 config 는 이 파일을 import 하지 않으므로 동작이 비트 동일하다.
#
#   [무엇을 하나 — 권장안 B "교사 기반 Gaussian 특징 장 + 미분 가능 렌더"]
#   - Gaussian 평균·공분산은 **교사(Qwen2-VL-2B) 답의 기하**에서 온다(사용자 결정 12-01: 깊이 = 교사 거리, LiDAR 깊이 감독 금지).
#       물체 ≤ 8 개 × 교사 시각 {0, 1, 2, 3 s}(현재 위치 + 교사가 말한 1/2/3 s 누적 변위) — 평균 = 교사 BEV 위치, z = 클래스 사전 높이.
#       차선·경계 12 개(전방 0/10/20 m 단면 × div_l, div_r, bnd_l, bnd_r) — 평균 = 교사가 말한 횡거리, 진행축으로 긴 타원.
#     공분산 = 상자 크기 항(L²/12, W²/12, 방위 회전) + **교사 거리 오차 항**(반경 σ_r = a_r + b_r·r, 접선 σ_t = a_t + b_t·r) + 미래 성장(c·τ)².
#       a·b·c 와 초기 불투명도(클래스 × 거리 구간별 교사 물체가 실제 물체와 짝지어질 확률의 로짓)는 navtrain(관문 token 제외)에서 보정한
#       calib dict 로 받는다(이 파일에 숫자를 박지 않음).
#   - Gaussian 특징 f_k = MLP(기하) + 교사 슬롯 은닉 토큰(detection 폴더 슬롯별 21 토큰 풀링 → 디코더의 동결 교사 사영) + 영상 특징(교사 위치를
#     카메라에 투영해 FPN 에서 표집) 사영. 불투명도 α_k = σ(보정 로짓 + Δ(f_k)), Δ 는 0 초기화.
#   - 미분 가능 래스터화(순수 PyTorch, 3DGS/GGS 식 (4) 의 앞→뒤 알파 합성): (i) 후보 궤적 경유점(BEV, 위에서 내려다보는 정사영, 높이 순)
#     에서 렌더 → MeanFlow u_θ 조건; (ii) 카메라 영상 평면(EWA 투영 Σ' = J Σ Jᵀ, 깊이 순)에서 렌더 → 동결 학생 FPN 특징 재구성 손실
#     (GGS 의 저해상 재구성 손실 L_LR 대응; RGB 대신 특징).
#   - u_θ 조건: c ← c + g ⊙ W·LN(render(z)), g 채널별 0 초기화 → 시작할 때 부모 PlanMeanFlowHead 와 비트 동일.
#     렌더 지점이 z(잡음 궤적)에 의존하므로 JVP(∂_z u)가 렌더를 지난다(순수 PyTorch 라 forward-mode AD 가능).
#   - 교사 출처(teacher_source): 'real' 이 표본의 교사 / 'donor' 다른 로그 교사(로그 단위 고정점 없는 순열, 기하·슬롯 토큰 모두) /
#     'off' 교사 Gaussian 없음(모듈·매개변수는 같음 — 렌더 0). 학생 보완 Gaussian(kind 6·7)은 따로 표시하고 기본 꺼짐.
import math

import torch
import torch.nn.functional as F
from torch import nn

from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

from .plan_meanflow import PlanMeanFlowHead

__all__ = ["KIND", "teacher_gaussians", "interp_obj_means", "render_alpha", "ewa_project", "camera_render",
           "TeacherGGSField", "PlanGGSCond", "PlanMeanFlowHeadGGS", "validate_calib"]

# Gaussian 종류(kind). 교사 = 0..5, 학생 보완 = 6..7(관문에서 기여를 따로 잰다).
KIND = dict(obj=0, map_div=4, map_bnd=5, stu_det=6, stu_map=7)
N_KIND = 8
N_CLS = 7          # NAVSIM 교사 클래스 (car, pedestrian, bicycle, traffic_cone, barrier, czone_sign, generic_object)
OBJ_TIMES = (0.0, 1.0, 2.0, 3.0)
LANE_Y = (0.0, 10.0, 20.0)
F_OBJ = 16         # tools/navsim/epdms92_lang/teacher_answers.py 의 obj 행 규약
F_MAP = 17

CALIB_KEYS = ("sig_r", "sig_t", "sig_fut", "z_center", "height", "range_edges", "obj_logit0",
              "map_sig_lat", "map_sig_long", "map_logit0")


def validate_calib(c):
    """보정 dict 형식 검사. 값은 navtrain(관문 token 제외)에서 tools/navsim/ggs/calib_teacher_geom.py 로 만든다."""
    miss = [k for k in CALIB_KEYS if k not in c]
    if miss:
        raise ValueError(f"GGS calib 키 없음 {miss}")
    if not (len(c["sig_r"]) == 2 and len(c["sig_t"]) == 2 and min(c["sig_r"]) >= 0 and min(c["sig_t"]) >= 0
            and c["sig_r"][0] > 0 and c["sig_t"][0] > 0):
        raise ValueError(f"GGS calib sig_r/sig_t 는 (a>0, b≥0): {c['sig_r']} {c['sig_t']}")
    if not (len(c["z_center"]) == N_CLS and len(c["height"]) == N_CLS and min(c["height"]) > 0):
        raise ValueError("GGS calib z_center/height 는 클래스 7 개")
    nb = len(c["range_edges"]) - 1
    if nb < 1 or any(b <= a for a, b in zip(c["range_edges"][:-1], c["range_edges"][1:])):
        raise ValueError(f"GGS calib range_edges 는 증가 수열: {c['range_edges']}")
    lg = torch.as_tensor(c["obj_logit0"])
    if tuple(lg.shape) != (N_CLS, nb) or not torch.isfinite(lg).all():
        raise ValueError(f"GGS calib obj_logit0 모양 {tuple(lg.shape)} ≠ ({N_CLS}, {nb}) 또는 비유한")
    if not (len(c["map_sig_lat"]) == 2 and min(c["map_sig_lat"]) > 0 and c["map_sig_long"] > 0 and len(c["map_logit0"]) == 2):
        raise ValueError("GGS calib map_* 형식")
    if c["sig_fut"] < 0:
        raise ValueError("GGS calib sig_fut ≥ 0")
    return c


def _rot2(h):
    c, s = torch.cos(h), torch.sin(h)
    return torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)


def teacher_gaussians(obj, mp, calib):
    """교사 답 배열 → 교사 Gaussian(3D 평균·공분산, 기울기 없음 — 상수 사전).
    obj (B,8,16), mp (B,17): teacher_answers.encode 규약(ego: x 전방, y 왼쪽; nan = 미상).
    반환 dict:
      obj_knots (B,8,4,2) 교사 시각 0/1/2/3 s 의 BEV 위치(미상 미래는 마지막 알려진 위치 유지), obj_z (B,8),
      obj_cov3 (B,8,3,3) 시각 0 공분산(상자 + 교사 오차; 미래 성장은 렌더 때 더함), obj_valid (B,8),
      obj_logit0 (B,8), obj_cls (B,8) long, obj_ttc (B,8) long, obj_hd (B,8)(nan 은 0), obj_hd_ok (B,8), obj_speed (B,8)
      map_mean3 (B,12,3), map_cov3 (B,12,3,3), map_valid (B,12), map_kind (B,12) long, map_logit0 (B,12)"""
    validate_calib(calib)
    if not obj.is_floating_point():
        obj = obj.float()
    mp = mp.to(obj.dtype)
    B = obj.shape[0]
    dev, dt = obj.device, obj.dtype
    if obj.shape[1:] != (8, F_OBJ) or mp.shape[1:] != (F_MAP,):
        raise ValueError(f"교사 기하 모양 obj {tuple(obj.shape)} mp {tuple(mp.shape)}")
    valid = obj[..., 0] > 0.5
    cls = obj[..., 1].nan_to_num(0).long().clamp(0, N_CLS - 1)
    xy0 = torch.stack([obj[..., 2], obj[..., 3]], -1).nan_to_num(0.0)
    L, W = obj[..., 4].nan_to_num(1.0).clamp_min(0.1), obj[..., 5].nan_to_num(1.0).clamp_min(0.1)
    hd_ok = torch.isfinite(obj[..., 6])
    hd = obj[..., 6].nan_to_num(0.0)
    mot = obj[..., 7]
    speed = obj[..., 8].nan_to_num(0.0)
    knots = [xy0]
    last = xy0
    for j in range(3):
        f = obj[..., 9 + 2 * j: 11 + 2 * j]
        ok = torch.isfinite(f).all(-1)
        static = (mot == 0)
        p = torch.where(ok[..., None], xy0 + f.nan_to_num(0.0), torch.where(static[..., None], xy0, last))
        knots.append(p)
        last = p
    knots = torch.stack(knots, 2)                                                     # (B,8,4,2)
    # 상자 항
    var_l, var_w = L.pow(2) / 12.0, W.pow(2) / 12.0
    iso = torch.maximum(var_l, var_w)
    Rh = _rot2(hd)
    box = Rh @ torch.diag_embed(torch.stack([var_l, var_w], -1)) @ Rh.transpose(-1, -2)
    box = torch.where(hd_ok[..., None, None], box, torch.diag_embed(torch.stack([iso, iso], -1)))
    # 교사 거리 오차 항(반경·접선)
    r = xy0.norm(dim=-1)
    u = torch.where((r > 1e-3)[..., None], xy0 / r.clamp_min(1e-3)[..., None], torch.tensor([1.0, 0.0], device=dev, dtype=dt))
    v = torch.stack([-u[..., 1], u[..., 0]], -1)
    sr = calib["sig_r"][0] + calib["sig_r"][1] * r
    st = calib["sig_t"][0] + calib["sig_t"][1] * r
    err = sr.pow(2)[..., None, None] * (u[..., :, None] * u[..., None, :]) + st.pow(2)[..., None, None] * (v[..., :, None] * v[..., None, :])
    cov2 = box + err
    zc = torch.as_tensor(calib["z_center"], device=dev, dtype=dt)[cls]
    hh = torch.as_tensor(calib["height"], device=dev, dtype=dt)[cls]
    cov3 = torch.zeros(B, 8, 3, 3, device=dev, dtype=dt)
    cov3[..., :2, :2] = cov2
    cov3[..., 2, 2] = hh.pow(2) / 12.0
    edges = torch.as_tensor(calib["range_edges"], device=dev, dtype=dt)
    rb = (torch.bucketize(r, edges[1:-1].contiguous(), right=True)).clamp(0, len(calib["range_edges"]) - 2)
    lg0 = torch.as_tensor(calib["obj_logit0"], device=dev, dtype=dt)[cls, rb]
    ttc = obj[..., 15].nan_to_num(4).long().clamp(0, 4)
    # 지도(차선·경계) — mp[4:16] = 단면 0/10/20 × (div_l, div_r, bnd_l, bnd_r), 크기(m). 왼쪽 = +y.
    mvalid_all = mp[:, 0] > 0.5
    lat = mp[:, 4:16].reshape(B, 3, 4)
    sign = torch.tensor([1.0, -1.0, 1.0, -1.0], device=dev, dtype=dt)
    kind = torch.tensor([KIND["map_div"], KIND["map_div"], KIND["map_bnd"], KIND["map_bnd"]], device=dev)
    ys = torch.tensor(LANE_Y, device=dev, dtype=dt)
    mx = ys[None, :, None].expand(B, 3, 4)
    my = lat.nan_to_num(0.0) * sign
    mvalid = torch.isfinite(lat) & mvalid_all[:, None, None]
    map_mean3 = torch.stack([mx, my, torch.zeros_like(mx)], -1).reshape(B, 12, 3)
    sl = torch.tensor(calib["map_sig_lat"], device=dev, dtype=dt)[(kind == KIND["map_bnd"]).long()]   # (4,)
    map_cov3 = torch.zeros(B, 3, 4, 3, 3, device=dev, dtype=dt)
    map_cov3[..., 0, 0] = float(calib["map_sig_long"]) ** 2
    map_cov3[..., 1, 1] = sl.pow(2)
    map_cov3[..., 2, 2] = 0.01
    mlg = torch.tensor(calib["map_logit0"], device=dev, dtype=dt)[(kind == KIND["map_bnd"]).long()]
    return dict(obj_knots=knots, obj_z=zc, obj_cov3=cov3, obj_valid=valid, obj_logit0=lg0, obj_cls=cls, obj_ttc=ttc,
                obj_hd=hd, obj_hd_ok=hd_ok, obj_speed=speed, obj_h=hh,
                map_mean3=map_mean3, map_cov3=map_cov3.reshape(B, 12, 3, 3), map_valid=mvalid.reshape(B, 12),
                map_kind=kind[None, None].expand(B, 3, 4).reshape(B, 12), map_logit0=mlg[None, None].expand(B, 3, 4).reshape(B, 12))


def interp_obj_means(knots, tau):
    """knots (..., 4, 2) 교사 시각 0/1/2/3 s, tau (T,) s → (..., T, 2) 구간 선형, 3 s 뒤는 2→3 s 기울기로 외삽."""
    tt = torch.tensor(OBJ_TIMES, device=knots.device, dtype=knots.dtype)
    idx = torch.bucketize(tau.clamp(0, 3.0), tt[1:-1].contiguous(), right=True).clamp(0, 2)    # 구간 [idx, idx+1]
    t0, t1 = tt[idx], tt[idx + 1]
    w = ((tau - t0) / (t1 - t0))                                                       # tau > 3 → w > 1 (외삽)
    p0 = knots[..., idx, :]
    p1 = knots[..., idx + 1, :]
    return p0 + w[:, None] * (p1 - p0)


def _inv2(c):
    a, b, d = c[..., 0, 0], c[..., 0, 1], c[..., 1, 1]
    det = (a * d - b * b).clamp_min(1e-12)
    return torch.stack([torch.stack([d, -b], -1), torch.stack([-b, a], -1)], -2) / det[..., None, None]


def render_alpha(points, mean, cov, opacity, feat, order, valid, alpha_max=0.99):
    """2D Gaussian 특징 래스터화(3DGS / GGS 식 (4) 앞→뒤 알파 합성, 순수 PyTorch).
    points (G,P,2), mean (G,K,2), cov (G,K,2,2), opacity (G,K) ∈ [0,1], feat (G,K,C), order (G,K)(작을수록 앞), valid (G,K) bool.
    F(p) = Σ_k f_k w_k(p) Π_{j<k}(1 − w_j(p)),  w_k(p) = min(α_k exp(−½ dᵀΣ_k⁻¹d), alpha_max)·valid_k.
    반환 (F (G,P,C), A (G,P) = 1 − Π_k(1 − w_k)). 정렬 순열은 상수(기울기는 값으로 흐름)."""
    key = torch.where(valid, order, torch.full_like(order, float("inf")))
    perm = torch.argsort(key.detach(), dim=-1, stable=True)                         # (G,K)
    g = lambda x: torch.gather(x, 1, perm.reshape(perm.shape + (1,) * (x.dim() - 2)).expand_as(x))  # noqa: E731
    mean, cov, opacity, feat, valid = g(mean), g(cov), g(opacity), g(feat), g(valid)
    d = points[:, :, None, :] - mean[:, None, :, :]                                  # (G,P,K,2)
    ic = _inv2(cov)[:, None]                                                         # (G,1,K,2,2)
    m = (d[..., :, None] * ic * d[..., None, :]).sum((-1, -2))                       # (G,P,K)
    w = (opacity[:, None, :] * torch.exp(-0.5 * m)).clamp(max=alpha_max) * valid[:, None, :].to(points.dtype)
    one_m = 1.0 - w
    trans = torch.cumprod(torch.cat([torch.ones_like(one_m[..., :1]), one_m[..., :-1]], -1), -1)   # Π_{j<k}
    wt = w * trans
    out = (wt[..., None] * feat[:, None, :, :]).sum(-2)
    A = 1.0 - torch.prod(one_m, -1)
    return out, A


def ewa_project(mean3, cov3, proj, eps_px=0.3, near=0.5):
    """카메라 투영(GGS 부록 식 12–13 의 Σ'' = J Σ Jᵀ 와 같은 1 차 근사; J 는 투영 행렬에서 바로 계산).
    mean3 (B,K,3), cov3 (B,K,3,3), proj (B,N,4,4) ego→영상(px). 반환 mean2 (B,N,K,2), cov2 (B,N,K,2,2), depth (B,N,K), front (B,N,K) bool."""
    Xh = torch.cat([mean3, torch.ones_like(mean3[..., :1])], -1)                    # (B,K,4)
    h = torch.einsum("bnij,bkj->bnki", proj, Xh)                                    # (B,N,K,4)
    w = h[..., 2]
    front = w > near
    ws = torch.where(front, w, torch.full_like(w, near))
    uv = h[..., :2] / ws[..., None]
    P = proj[:, :, None, :3, :3]                                                     # (B,N,1,3,3)
    J = (P[..., :2, :] - uv[..., :, None] * P[..., 2:3, :]) / ws[..., None, None]   # (B,N,K,2,3)
    cov2 = J @ cov3[:, None] @ J.transpose(-1, -2)
    cov2 = cov2 + eps_px * torch.eye(2, device=cov2.device, dtype=cov2.dtype)
    return uv, cov2, w, front


def camera_render(mean3, cov3, opacity, feat, valid, proj, image_wh, stride=16):
    """카메라마다 stride 격자 화소 중심에서 깊이 순 알파 합성 렌더. 반환 F (B,N,h,w,C), A (B,N,h,w)."""
    B, K, _ = mean3.shape
    N = proj.shape[1]
    W, H = int(image_wh[0]), int(image_wh[1])
    hh, ww = H // stride, W // stride
    ys = (torch.arange(hh, device=mean3.device, dtype=mean3.dtype) + 0.5) * stride
    xs = (torch.arange(ww, device=mean3.device, dtype=mean3.dtype) + 0.5) * stride
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pts = torch.stack([gx, gy], -1).reshape(1, hh * ww, 2).expand(B * N, -1, -1)
    uv, cov2, depth, front = ewa_project(mean3, cov3, proj)
    val = (valid[:, None, :] & front).reshape(B * N, K)
    F_, A = render_alpha(pts, uv.reshape(B * N, K, 2), cov2.reshape(B * N, K, 2, 2),
                         opacity[:, None].expand(B, N, K).reshape(B * N, K),
                         feat[:, None].expand(B, N, K, feat.shape[-1]).reshape(B * N, K, -1),
                         depth.reshape(B * N, K), val)
    return F_.reshape(B, N, hh, ww, -1), A.reshape(B, N, hh, ww)


class TeacherGGSField(nn.Module):
    """교사 Gaussian → 특징 f_k·불투명도 α_k(학습). 평균·공분산은 교사 기하(상수)이고 종류별 공분산 배율만 학습(0 초기화 = 보정값)."""

    def __init__(self, feat_dims=64, teacher_dims=256, img_dims=256, use_teacher_tok=True, use_img=True):
        super().__init__()
        C = feat_dims
        self.C, self.use_teacher_tok, self.use_img = C, bool(use_teacher_tok), bool(use_img)
        self.geom = nn.Sequential(nn.Linear(13, C), nn.SiLU(), nn.Linear(C, C))
        self.cls_emb = nn.Embedding(N_CLS + 1, C)       # 마지막 = 지도
        self.kind_emb = nn.Embedding(N_KIND, C)
        self.ttc_emb = nn.Embedding(5, C)
        self.tok_proj = nn.Sequential(nn.LayerNorm(teacher_dims), nn.Linear(teacher_dims, C)) if self.use_teacher_tok else None
        self.img_proj = nn.Sequential(nn.LayerNorm(img_dims), nn.Linear(img_dims, C)) if self.use_img else None
        self.out_norm = nn.LayerNorm(C)
        self.op_delta = nn.Linear(C, 1)
        nn.init.zeros_(self.op_delta.weight); nn.init.zeros_(self.op_delta.bias)
        self.log_scale = nn.Parameter(torch.zeros(N_KIND))   # 공분산 배율 exp(2·s), 0 = 보정값 그대로

    def _geom_vec(self, xy, z, cov3, hd, hd_ok, speed, tnorm):
        sd = torch.diagonal(cov3, dim1=-2, dim2=-1).clamp_min(1e-6).sqrt().log()
        return torch.cat([xy / 10.0, z[..., None] / 2.0, sd,  # 수정(2026-12-01): 위치 척도 /50 → /10(±2 m 횡 차이가 특징에 보이게)
                          torch.sin(hd)[..., None] * hd_ok[..., None],
                          torch.cos(hd)[..., None] * hd_ok[..., None], hd_ok[..., None].float(), speed[..., None] / 10.0,
                          tnorm[..., None], torch.zeros_like(tnorm)[..., None], torch.zeros_like(tnorm)[..., None]], -1)

    def forward(self, gs, obj_tok=None, map_tok=None, obj_img=None, map_img=None):
        """gs = teacher_gaussians(...) 결과. obj_tok (B,8,Dt)/map_tok (B,12,Dt) 동결 교사 사영 슬롯 특징, obj_img/map_img 영상 표집 특징.
        반환 dict(obj_feat (B,8,C), obj_op (B,8), map_feat (B,12,C), map_op (B,12), obj_scale (B,8), map_scale (B,12))."""
        B = gs["obj_valid"].shape[0]
        z0 = torch.zeros_like(gs["obj_speed"])
        go = self._geom_vec(gs["obj_knots"][:, :, 0], gs["obj_z"], gs["obj_cov3"], gs["obj_hd"], gs["obj_hd_ok"].float(),
                            gs["obj_speed"], z0)
        fo = self.geom(go) + self.cls_emb(gs["obj_cls"]) + self.kind_emb(torch.full_like(gs["obj_cls"], KIND["obj"])) + self.ttc_emb(gs["obj_ttc"])
        mz = torch.zeros_like(gs["map_logit0"])
        gm = self._geom_vec(gs["map_mean3"][..., :2], gs["map_mean3"][..., 2], gs["map_cov3"], mz, mz, mz, mz)
        fm = self.geom(gm) + self.cls_emb(torch.full_like(gs["map_kind"], N_CLS)) + self.kind_emb(gs["map_kind"]) \
            + self.ttc_emb(torch.full_like(gs["map_kind"], 4))
        if self.use_teacher_tok:
            if obj_tok is None or map_tok is None:
                raise RuntimeError("GGS: use_teacher_tok 인데 교사 슬롯 토큰이 없다")
            fo = fo + self.tok_proj(obj_tok.to(fo.dtype)); fm = fm + self.tok_proj(map_tok.to(fm.dtype))
        if self.use_img:
            if obj_img is None or map_img is None:
                raise RuntimeError("GGS: use_img 인데 영상 표집 특징이 없다")
            fo = fo + self.img_proj(obj_img.to(fo.dtype)); fm = fm + self.img_proj(map_img.to(fm.dtype))
        fo, fm = self.out_norm(fo), self.out_norm(fm)
        oo = torch.sigmoid(gs["obj_logit0"] + self.op_delta(fo)[..., 0])
        om = torch.sigmoid(gs["map_logit0"] + self.op_delta(fm)[..., 0])
        so = torch.exp(2.0 * self.log_scale[KIND["obj"]]).expand(B, 8)
        sm = torch.exp(2.0 * self.log_scale[gs["map_kind"]])
        return dict(obj_feat=fo, obj_op=oo, map_feat=fm, map_op=om, obj_scale=so, map_scale=sm)


class PlanGGSCond(nn.Module):
    """후보 궤적 경유점에서 교사 Gaussian 특징 장을 BEV 로 렌더 → u_θ 조건 벡터(채널 게이트 0 초기화)."""

    # 수정(2026-12-01, CPU toy 시험 8 첫 실행 불통과 → 원인 수정): 경유점 한 점에서만 렌더하면 알파 가중 특징 합이라
    #   '물체가 왼쪽인지 오른쪽인지'(방향)가 사라진다(toy: real 1.53 m ≈ 섞기 1.56 m). 경유점마다 진행 방향 기준 국소 탐침 격자
    #   (전방 {−2, 0, +3} m × 횡 {−3.5, −1.75, 0, 1.75, 3.5} m = 15 점)에서 렌더해 국소 BEV 조각을 만든다(GGS 가 영상 격자 전체를 렌더하는 것의 축소판).
    PROBE_FWD = (-2.0, 0.0, 3.0)
    PROBE_LAT = (-3.5, -1.75, 0.0, 1.75, 3.5)

    def __init__(self, feat_dims=64, ego_fut_ts=8, hidden_dims=256, dt=0.5, ego_fwd=1.461, sig_fut=0.5, probe_dims=64):
        super().__init__()
        self.C, self.T, self.dt, self.ego_fwd = feat_dims, ego_fut_ts, float(dt), float(ego_fwd)
        self.sig_fut = float(sig_fut)
        pf = torch.tensor(self.PROBE_FWD); pl = torch.tensor(self.PROBE_LAT)
        self.register_buffer("probes", torch.stack(torch.meshgrid(pf, pl, indexing="ij"), -1).reshape(-1, 2), persistent=False)
        self.P = self.probes.shape[0]
        self.probe_enc = nn.Sequential(nn.LayerNorm(self.P * (feat_dims + 1)), nn.Linear(self.P * (feat_dims + 1), probe_dims), nn.SiLU())
        D = ego_fut_ts * probe_dims
        self.norm = nn.LayerNorm(D)
        self.proj = nn.Linear(D, hidden_dims)
        self.gate = nn.Parameter(torch.zeros(hidden_dims))

    def context(self, gs, fld):
        """표본별 렌더 문맥(경유점 시각별 평균 포함). 반환 dict — 행 색인 없이 표본 단위."""
        tau = torch.arange(1, self.T + 1, device=gs["obj_knots"].device, dtype=gs["obj_knots"].dtype) * self.dt
        om = interp_obj_means(gs["obj_knots"], tau)                                     # (B,8,T,2)
        B = om.shape[0]
        mm = gs["map_mean3"][..., :2][:, :, None].expand(B, 12, self.T, 2)
        mean = torch.cat([om, mm], 1)                                                    # (B,20,T,2)
        ocov = gs["obj_cov3"][..., :2, :2] * fld["obj_scale"][..., None, None]
        mcov = gs["map_cov3"][..., :2, :2] * fld["map_scale"][..., None, None]
        cov = torch.cat([ocov, mcov], 1)                                                 # (B,20,2,2)
        grow = torch.cat([torch.ones(B, 8, device=cov.device, dtype=cov.dtype), torch.zeros(B, 12, device=cov.device, dtype=cov.dtype)], 1)
        op = torch.cat([fld["obj_op"], fld["map_op"]], 1)
        feat = torch.cat([fld["obj_feat"], fld["map_feat"]], 1)
        top = torch.cat([gs["obj_z"] + 0.5 * gs["obj_h"], torch.zeros_like(fld["map_op"])], 1)
        order = -top                                                                     # 위에서 내려다봄: 높은 것이 앞
        valid = torch.cat([gs["obj_valid"], gs["map_valid"]], 1)
        return dict(mean=mean, cov=cov, grow=grow, tau=tau, op=op, feat=feat, order=order, valid=valid)

    def render_rows(self, traj_m, ctx, row2s):
        """traj_m (R,T,2) m 누적 궤적(rear-axle), row2s (R,) 표본 색인 → (R,T,C+1)."""
        R, T, _ = traj_m.shape
        # 자차 상자 중심 = 경유점 + 진행 방향 × ego_fwd (진행 방향 = 직전 경유점 차분, 첫 점은 원점에서)
        prev = torch.cat([torch.zeros_like(traj_m[:, :1]), traj_m[:, :-1]], 1)
        dv = traj_m - prev
        hd = dv / dv.norm(dim=-1, keepdim=True).clamp_min(0.1)
        ctr = traj_m + self.ego_fwd * hd
        lat = torch.stack([-hd[..., 1], hd[..., 0]], -1)                               # 왼쪽 단위 벡터
        pr = self.probes.to(traj_m.dtype)
        pts = ctr[:, :, None] + pr[None, None, :, 0:1] * hd[:, :, None] + pr[None, None, :, 1:2] * lat[:, :, None]   # (R,T,P,2)
        mean = ctx["mean"][row2s].permute(0, 2, 1, 3).reshape(R * T, -1, 2)            # (R*T,K,2)
        K = mean.shape[1]
        g2 = (self.sig_fut * ctx["tau"]).pow(2)                                          # (T,)
        cov = ctx["cov"][row2s][:, None] + (ctx["grow"][row2s][:, None, :, None, None] * g2[None, :, None, None, None]
                                            * torch.eye(2, device=traj_m.device, dtype=traj_m.dtype))
        rep = lambda x: x[row2s][:, None].expand(R, T, *x.shape[1:]).reshape(R * T, *x.shape[1:])  # noqa: E731
        Fo, A = render_alpha(pts.reshape(R * T, self.P, 2), mean, cov.reshape(R * T, K, 2, 2), rep(ctx["op"]), rep(ctx["feat"]),
                             rep(ctx["order"]), rep(ctx["valid"]))
        return torch.cat([Fo.reshape(R, T, self.P, -1), A.reshape(R, T, self.P, 1)], -1)   # (R,T,P,C+1)

    def forward(self, traj_m, ctx, row2s):
        R = traj_m.shape[0]
        x = self.probe_enc(self.render_rows(traj_m, ctx, row2s).reshape(R, self.T, -1)).reshape(R, -1)
        return self.gate * self.proj(self.norm(x))


@PLUGIN_LAYERS.register_module()
class PlanMeanFlowHeadGGS(PlanMeanFlowHead):
    """PlanMeanFlowHead + 교사 Gaussian 특징 렌더 조건. ggs_enable=False 면 부모와 같은 매개변수·계산.
    u_θ(z, r, t | h, y, G): c = cond(h, y, r, t) + g ⊙ W·LN(render_G(denorm(z))). render 는 z 에 의존 → JVP 가 렌더를 지난다."""

    def __init__(self, *args, ggs_enable=True, teacher_source="real", feat_dims=64, teacher_dims=256, img_dims=256,
                 use_teacher_tok=True, use_img=True, calib=None, rec_weight=0.1, rec_stride=16,
                 norm_scale=(34.0, 24.0), norm_offset=(32.0, -1.0), ego_fwd=1.461, **kwargs):
        super().__init__(*args, **kwargs)
        assert teacher_source in ("real", "donor", "off"), teacher_source
        self.ggs_enable, self.teacher_source = bool(ggs_enable), teacher_source
        self.rec_weight, self.rec_stride = float(rec_weight), int(rec_stride)
        self.register_buffer("ggs_norm_scale", torch.tensor(norm_scale, dtype=torch.float32), persistent=False)
        self.register_buffer("ggs_norm_offset", torch.tensor(norm_offset, dtype=torch.float32), persistent=False)
        if self.ggs_enable:
            if calib is None:
                raise ValueError("GGS: calib(교사 기하 보정 dict) 필요")
            self.calib = validate_calib(dict(calib))
            self.ggs_field = TeacherGGSField(feat_dims, teacher_dims, img_dims, use_teacher_tok, use_img)
            self.ggs_cond = PlanGGSCond(feat_dims, self.ego_fut_ts, self.hidden_dims, ego_fwd=ego_fwd,
                                        sig_fut=float(self.calib["sig_fut"]))
            self.ggs_rec = nn.Linear(feat_dims, img_dims) if self.rec_weight > 0 else None

    def _denorm(self, zn):
        R = zn.shape[0]
        return zn.reshape(R, self.ego_fut_ts, 2) * self.ggs_norm_scale + self.ggs_norm_offset

    def forward(self, z, r, t, h, y, gctx=None):
        c = self.cond(h, y, r, t)
        if self.ggs_enable:
            if gctx is None:
                raise RuntimeError("GGS: 렌더 문맥(gctx) 없음")
            c = c + self.ggs_cond(self._denorm(z), gctx["ctx"], gctx["row2s"])
        x = self.in_proj(z)
        for b in self.blocks:
            x = b(x, c)
        from .plan_meanflow import _modulate
        shift, scale = self.out_ada(c).chunk(2, dim=-1)
        return self.out(_modulate(self.out_norm(x), shift, scale))

    def dudt_jvp(self, z, r, t, h, y, v, gctx=None):
        def fn(z_, r_, t_):
            return self.forward(z_, r_, t_, h, y, gctx)
        with torch.no_grad():
            _, dudt = torch.func.jvp(fn, (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        return dudt

    def meanflow_loss(self, x, e, h, y, valid, t=None, r=None, gctx=None):
        R = x.shape[0]
        if t is None:
            t, r = self.sample_t_r(R, x.device)
        z = (1.0 - t)[:, None] * x + t[:, None] * e
        v = e - x
        dudt = self.dudt_jvp(z, r, t, h, y, v, gctx)
        u_tgt = (v - (t - r)[:, None] * dudt).detach()
        u = self.forward(z, r, t, h, y, gctx)
        err = (u - u_tgt) * valid
        l2 = err.pow(2).sum(-1)
        w = 1.0 / (l2.detach() + self.adaptive_c).pow(self.adaptive_p)
        row = (valid.sum(-1) > 0).to(l2.dtype)
        loss = (w * l2 * row).sum() / row.sum().clamp_min(1.0)
        return self.loss_weight * loss, dict(mf_mse=(l2 * row).sum().detach() / row.sum().clamp_min(1.0))

    def sample(self, e, h, y, gctx=None):
        R = e.shape[0]
        one = torch.ones(R, device=e.device, dtype=e.dtype)
        if self.infer_steps == 1:
            return e - self.forward(e, 0.0 * one, one, h, y, gctx)
        half = 0.5 * one
        zm = e - 0.5 * self.forward(e, half, one, h, y, gctx)
        return zm - 0.5 * self.forward(zm, 0.0 * one, half, h, y, gctx)

    # ---------- 교사 Gaussian 문맥 ----------
    def build_context(self, obj, mp, obj_tok=None, map_tok=None, obj_img=None, map_img=None):
        """표본 단위 교사 Gaussian 과 렌더 문맥. teacher_source='off' 면 모든 교사 Gaussian 을 무효로 둔다(모듈·매개변수 동일, 렌더 0)."""
        gs = teacher_gaussians(obj, mp, self.calib)
        if self.teacher_source == "off":
            gs["obj_valid"] = torch.zeros_like(gs["obj_valid"]); gs["map_valid"] = torch.zeros_like(gs["map_valid"])
        fld = self.ggs_field(gs, obj_tok, map_tok, obj_img, map_img)
        return gs, fld, self.ggs_cond.context(gs, fld)

    def rec_loss(self, gs, fld, proj, image_wh, target, eps=0.05):
        """GGS L_LR 대응: 교사 Gaussian 을 카메라에 렌더한 특징 → 사영 → 동결 학생 FPN 특징(target (B,N,Cimg,h,w), detach)과의 1 − cos,
        렌더 불투명도 A 로 가중(A > eps 화소만). LiDAR·깊이 감독 없음."""
        if self.ggs_rec is None:
            return None
        B = gs["obj_valid"].shape[0]
        m3 = torch.cat([torch.cat([gs["obj_knots"][:, :, 0], gs["obj_z"][..., None]], -1), gs["map_mean3"]], 1)
        c3 = torch.cat([gs["obj_cov3"] * fld["obj_scale"][..., None, None], gs["map_cov3"] * fld["map_scale"][..., None, None]], 1)
        op = torch.cat([fld["obj_op"], fld["map_op"]], 1)
        ft = torch.cat([fld["obj_feat"], fld["map_feat"]], 1)
        va = torch.cat([gs["obj_valid"], gs["map_valid"]], 1)
        Fr, A = camera_render(m3, c3, op, ft, va, proj, image_wh, self.rec_stride)
        pred = self.ggs_rec(Fr)                                                          # (B,N,h,w,Cimg)
        tgt = target.detach().permute(0, 1, 3, 4, 2)
        if tgt.shape[:4] != pred.shape[:4]:
            raise ValueError(f"GGS rec: 렌더 격자 {tuple(pred.shape[:4])} ≠ 표적 {tuple(tgt.shape[:4])}")
        cos = F.cosine_similarity(pred, tgt.to(pred.dtype), dim=-1)
        m = (A > eps).to(A.dtype) * A
        return self.rec_weight * ((1.0 - cos) * m).sum() / m.sum().clamp_min(1.0)
