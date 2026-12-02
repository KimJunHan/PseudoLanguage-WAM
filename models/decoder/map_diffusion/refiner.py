# 수정(2026-11-26): 사용자 지시 "지도 쪽 — 언어 기반 방법의 확산 방법으로 성능 개선" — 새 파일.
#   지도 폴리라인 절단 확산 정제기(MapLangDiffusionRefiner). 설계·판정 규칙 docs/nusc_map_lang_diffusion_20261126.md §3·§4.
#
# [무엇] 디코더가 낸 마지막 층 지도 폴리라인(100 개 × 20 점)을 '잡음 섞인 표본 x_t(t = t_star)' 로 보고,
#   잡음 제거기 f(x_t, t, 영상 특징, 언어 교사 토큰) → x0 를 DDIM(결정적, η = 0)으로 t_star → … → 0 몇 걸음 돌려 꼭짓점을 고친다.
#   점수·클래스는 바꾸지 않는다(순위 손상 없음 — 꼭짓점 위치만 고침). DiffusionDrive 의 절단 확산(앵커에서 짧은 잡음 구간만)과 같은 생각을
#   계획 대신 지도 폴리라인에 쓴 것이고, 출발점이 앵커가 아니라 디코더 예측이다.
# [언어 조건] 각 계층에 0 초기화 채널 게이트 교차 어텐션(F + g ⊙ A, A = 교사 토큰(Qwen2-VL-2B 캐시 18층)에 대한 어텐션 출력).
#   teacher_mode="on"  : 실제 교사 토큰.
#   teacher_mode="mask": 같은 구조·같은 매개변수 수, 교사 토큰을 0 으로 바꿔 넣는다 → K·V 가 표본과 무관한 상수 → A 는 학습되는 상수(정보 0).
#   (주의 마스크로 모두 가리면 softmax 가 비어 NaN 이 되므로 0 토큰을 쓴다.)
# [학습] 두 종류 입력을 같은 잡음 제거기로, 정답 = GT 폴리라인(x0 예측):
#   (1) 실제 예측 그룹: 마지막 층 예측 100 개(detach) 를 t_star 로. 손실은 헝가리안 정합(마지막 층, 주 손실과 같은 정합)된 것만, 목표 = 그 GT 의 최적 순열.
#   (2) 잡음 GT 그룹 G 개: GT(순열 0) 를 정규화 좌표에서 x_t = √ᾱ_t x0 + √(1−ᾱ_t) ε, t ~ U{1..T_trunc}, ε = (요소 전체 이동 + 꼭짓점별)/√2.
#   그룹마다 잡음 제거기를 따로 부른다(배치 차원도 섞지 않음) → 그룹끼리, 그리고 디코더 정합 쿼리와 정보가 섞일 길이 구조적으로 없다.
#   잡음 제거기 입력은 모두 detach(디코더 예측·GT) — 디코더 정합 쿼리 순전파 값은 정제기 유무와 무관하다(시험 T1).
#   기울기는 정제기 자신과 영상 특징(백본·FPN)으로만 흐른다(변형 집계가 특징 지도를 읽음).
# [정밀도] 정제기 전부 fp32(새 모듈 규칙). 특징 지도는 디코더가 받은 것을 그대로 쓴다(디코더 map_deformable 과 같은 호출).
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn.bricks.registry import ATTENTION, POSITIONAL_ENCODING, PLUGIN_LAYERS
from mmcv.utils import build_from_cfg
from mmcv.runner import BaseModule

from ...encoder.projector.qwen_projector import build_qwen_projector

__all__ = ["MapLangDiffusionRefiner"]


def cosine_alpha_bar(T, s=0.008):
    t = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0]).clamp(min=1e-8)          # ᾱ_0 = 1


def timestep_embed(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    a = t.float()[..., None] * freqs
    return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)


class _Layer(nn.Module):
    def __init__(self, embed_dims, num_heads, deform_cfg, teacher_dims, ffn_dims, gate_init):
        super().__init__()
        self.deform = build_from_cfg(deform_cfg, ATTENTION)
        self.norm1 = nn.LayerNorm(embed_dims)
        self.self_attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=0.0, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dims)
        self.cross_attn = nn.MultiheadAttention(embed_dims, num_heads, dropout=0.0, batch_first=True)
        self.gate = nn.Parameter(torch.full((embed_dims,), float(gate_init)))
        self.norm3 = nn.LayerNorm(embed_dims)
        self.ffn = nn.Sequential(nn.Linear(embed_dims, ffn_dims), nn.ReLU(inplace=True), nn.Linear(ffn_dims, embed_dims))
        self.norm4 = nn.LayerNorm(embed_dims)


@PLUGIN_LAYERS.register_module()
class MapLangDiffusionRefiner(BaseModule):
    def __init__(self, deformable, anchor_encoder, embed_dims=256, num_heads=8, num_layers=2, num_cls=3,
                 num_sample=20, roi_size=(30, 60), T=1000, T_trunc=50, t_star=20, infer_steps=(20, 10, 0),
                 num_noise_groups=2, teacher_mode="on", qwen_hidden_dim=1536, proj_hidden=512, gate_init=0.0,
                 ffn_dims=512, init_cfg=None):
        super().__init__(init_cfg)
        if teacher_mode not in ("on", "mask"):
            raise ValueError(f"teacher_mode {teacher_mode} (on|mask)")
        if deformable.get("residual_mode", "add") != "add":
            raise ValueError("정제기 변형 집계는 residual_mode='add' 여야 한다")
        steps = list(infer_steps)
        if steps[0] != t_star or steps[-1] != 0 or any(a <= b for a, b in zip(steps, steps[1:])):
            raise ValueError(f"infer_steps {steps} 는 t_star={t_star} 에서 0 까지 줄어야 한다")
        if not (0 < t_star <= T_trunc < T):
            raise ValueError("0 < t_star ≤ T_trunc < T")
        self.embed_dims, self.num_cls, self.num_sample = embed_dims, num_cls, num_sample
        self.T, self.T_trunc, self.t_star, self.infer_steps = T, T_trunc, t_star, steps
        self.num_noise_groups, self.teacher_mode = int(num_noise_groups), teacher_mode
        self.register_buffer("alpha_bar", cosine_alpha_bar(T).float(), persistent=False)
        self.register_buffer("half_roi", torch.tensor([roi_size[0] / 2, roi_size[1] / 2], dtype=torch.float32), persistent=False)
        self.anchor_encoder = build_from_cfg(anchor_encoder, POSITIONAL_ENCODING)
        self.t_mlp = nn.Sequential(nn.Linear(embed_dims, embed_dims), nn.SiLU(), nn.Linear(embed_dims, embed_dims))
        self.cls_embed = nn.Embedding(num_cls, embed_dims)
        self.kv_proj = build_qwen_projector(qwen_hidden_dim, proj_hidden, embed_dims)
        self.layers = nn.ModuleList([_Layer(embed_dims, num_heads, deformable, qwen_hidden_dim, ffn_dims, gate_init)
                                     for _ in range(num_layers)])
        self.delta_heads = nn.ModuleList([nn.Sequential(nn.Linear(embed_dims, embed_dims), nn.ReLU(inplace=True),
                                                        nn.Linear(embed_dims, num_sample * 2)) for _ in range(num_layers)])

    def init_weights(self):
        # 변형 집계의 init_weight 는 부모 디코더 init_weights 의 modules() 순회가 부른다(디코더 map_deformable 과 같은 초기화).
        for h in self.delta_heads:            # 0 초기화: 학습 시작 때 x0̂ = x_t (항등 정제)
            nn.init.zeros_(h[-1].weight); nn.init.zeros_(h[-1].bias)

    # ------------------------------------------------------------------ 좌표 변환 (미터 ↔ 정규화 [-1, 1])
    def to_unit(self, x):
        return (x.reshape(*x.shape[:-1], self.num_sample, 2) / self.half_roi).flatten(-2)   # 수정(검토 MINOR): view → reshape

    def to_metric(self, u):
        return (u.reshape(*u.shape[:-1], self.num_sample, 2) * self.half_roi).flatten(-2)

    # ------------------------------------------------------------------ 교사 K/V
    def teacher_kv(self, qwen_hidden, qwen_mask):
        if qwen_hidden is None:
            raise RuntimeError("MapLangDiffusionRefiner: qwen_hidden 이 없다(조용히 건너뛰지 않는다)")
        qh = qwen_hidden.float()
        if self.teacher_mode == "mask":
            qh = torch.zeros_like(qh)       # 표본 정보 0(구조·매개변수는 같음)
            kpm = None
        else:
            kpm = None if (qwen_mask is None or bool(qwen_mask.bool().all())) else ~qwen_mask.bool()
        return self.kv_proj(qh), kpm

    # ------------------------------------------------------------------ 잡음 제거기 한 번
    def denoise(self, x_t, t, cls, feature_maps, metas, kv, kpm, key_padding=None):
        """x_t (B,Q,40) 미터, t (B,Q) long, cls (B,Q) long. 반환 계층별 x0̂ 목록(미터). key_padding (B,Q) True=패딩."""
        x_t = x_t.float()
        feat = self.t_mlp(timestep_embed(t, self.embed_dims)) + self.cls_embed(cls)
        u = self.to_unit(x_t)
        outs = []
        anchor = x_t
        for layer, head in zip(self.layers, self.delta_heads):
            embed = self.anchor_encoder(anchor)
            embed = embed[0] if isinstance(embed, (tuple, list)) else embed
            feat = layer.norm1(layer.deform(feat, anchor, embed, feature_maps, metas).float())
            q = feat + embed
            sa = layer.self_attn(q, q, feat, key_padding_mask=key_padding, need_weights=False)[0]
            feat = layer.norm2(feat + sa)
            ca = layer.cross_attn(feat + embed, kv, kv, key_padding_mask=kpm, need_weights=False)[0]
            feat = layer.norm3(feat + layer.gate * ca)          # F + g ⊙ A
            feat = layer.norm4(feat + layer.ffn(feat))
            u = u + head(feat)                                  # 누적 갱신(층마다 x0̂ 추정)
            anchor = self.to_metric(u)
            outs.append(anchor)
        return outs

    # ------------------------------------------------------------------ 추론: DDIM(η = 0), t_star → 0
    @torch.no_grad()
    def sample(self, pred, cls, feature_maps, metas):
        kv, kpm = self.teacher_kv(metas.get("qwen_hidden"), metas.get("qwen_mask"))
        B, Q = pred.shape[:2]
        x = pred.float()
        steps = self.infer_steps
        for a, b in zip(steps[:-1], steps[1:]):
            t = torch.full((B, Q), a, dtype=torch.long, device=x.device)
            x0 = self.denoise(x, t, cls, feature_maps, metas, kv, kpm)[-1]
            if b == 0:
                x = x0
            else:
                ab_a, ab_b = self.alpha_bar[a], self.alpha_bar[b]
                ua, u0 = self.to_unit(x), self.to_unit(x0)
                eps = (ua - ab_a.sqrt() * u0) / (1 - ab_a).sqrt()
                x = self.to_metric(ab_b.sqrt() * u0 + (1 - ab_b).sqrt() * eps)
        return x.to(pred.dtype)

    # ------------------------------------------------------------------ 학습: 잡음 GT 그룹 만들기
    def noised_gt(self, gt_pts, gt_cls, device):
        """gt_pts: 표본별 (N_i, P, 40) 또는 (N_i, P, 20, 2) 미터 순열 묶음. 순열 0 을 쓴다. 반환 (x_t, t, cls, x0, pad) — 그룹 하나."""
        B = len(gt_pts)
        n = [len(g) for g in gt_pts]
        N = max(n) if n else 0
        if N == 0:
            return None
        x0 = torch.zeros(B, N, self.num_sample * 2, device=device)
        cls = torch.zeros(B, N, dtype=torch.long, device=device)
        pad = torch.ones(B, N, dtype=torch.bool, device=device)
        for b, (g, c) in enumerate(zip(gt_pts, gt_cls)):
            if len(g) == 0:
                continue
            g = g.to(device).float()
            g = g.flatten(2, 3) if g.dim() == 4 else g
            x0[b, :len(g)] = g[:, 0]
            cls[b, :len(g)] = c.to(device).long()
            pad[b, :len(g)] = False
        if not torch.isfinite(x0[~pad]).all():
            raise RuntimeError("잡음 GT: 순열 0 GT 에 비유한 값(정답 자료 확인)")
        t = torch.randint(1, self.T_trunc + 1, (B, N), device=device)
        ab = self.alpha_bar[t][..., None]
        eps = (torch.randn(B, N, 1, 2, device=device).expand(B, N, self.num_sample, 2).flatten(-2)
               + torch.randn(B, N, self.num_sample * 2, device=device)) / math.sqrt(2.0)
        u_t = ab.sqrt() * self.to_unit(x0) + (1 - ab).sqrt() * eps
        x_t = self.to_metric(u_t)
        # 패딩 자리는 0 좌표(손실·어텐션에서 빠짐). 모든 자리가 패딩인 표본(GT 0 개)은 self-attn 이 비지 않게 첫 자리를 연다(손실 없음).
        x_t = torch.where(pad[..., None], torch.zeros_like(x_t), x_t)
        attn_pad = pad.clone()
        empty = pad.all(1)
        attn_pad[empty, 0] = False
        return dict(x_t=x_t, t=t, cls=cls, x0=x0, pad=pad, attn_pad=attn_pad)
