# 수정(2026-12-01): 사용자 결정 "지도 개선 후보 R1 + C1 진행" — 새 파일(기존 소스 무수정). 설계·사전 등록 docs/nusc_map_gap_audit_20261201.md §7.
#   R1(재현 수정): HiP-AD 논문 §3.2 식 1 — det↔map 통합 self-attention 에 거리 기하 편향 −τ(q)·D 를 더한다.
#       거리 정의·τ 초기화는 상류 코드(archive/refactor_20261015/pre_refactor_snapshot/models/separate_attn.py:501-590 get_distance_attn_mask,
#       sparse_onedecoder.py distance_tau = Linear(256, 8), weight 0·bias U(0, 2))와 같다:
#       det = 점(중심 x, y), map = 폴리라인(20 점), 점–점 거리 / 점–폴리라인 최소 거리 / 폴리라인–폴리라인 점쌍 최소 거리(m).
#   C1(교사 연결 기여): 지도 질의 → 교사 context 영상 토큰(6 캠 × 10 × 18 칸) 교차 어텐션에 같은 꼴의 기하 편향(투영 칸 거리 × τ)을 더한다.
#   MultiheadFlashAttention 은 attn_mask 를 받지 않으므로(assert) 편향이 있는 어텐션은 torch SDPA(float attn_mask)로 계산한다.
#   코어 정밀도는 FlashAttention 과 같게 bf16(입력 dtype 으로 복원), 사영은 입력 dtype.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn.bricks.registry import ATTENTION

__all__ = ["GeoBiasMHA", "detmap_distance", "GeoDetMapAttention", "biased_flash_mha", "teacher_cell_distance"]

GROUND_Z = -1.84023          # 지도 변형 집계 kps_generator ground_height 와 같다(라이다 좌표 지면 높이)
TEACHER_GRID = (10, 18)      # tools/vla_teacher/laq_cache_layout.py TOKENS_PER_CAM=180, tools/teacher2b_geom/residual_probe.py GH, GW
TEACHER_IMG_WH = (1600.0, 900.0)
TEACHER_CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")  # 캐시 순서
MIN_DEPTH = 0.1
D_MAX_CELLS = 30.0           # 칸 단위 거리 상한(투영 안 되는 캠의 칸 = 이 값)


def _sdpa_bf16(q, k, v, bias, dropout_p):
    """q (B,H,T,D), k/v (B,H,S,D), bias (B,H,T,S) float → (B,H,T,D). FlashAttention 처럼 코어만 bf16."""
    in_dtype = q.dtype
    out = F.scaled_dot_product_attention(q.to(torch.bfloat16), k.to(torch.bfloat16), v.to(torch.bfloat16),
                                         attn_mask=None if bias is None else bias.to(torch.bfloat16),
                                         dropout_p=dropout_p, is_causal=False)
    return out.to(in_dtype)


class GeoBiasMHA(nn.Module):
    """in/out 사영을 가진 다중 헤드 어텐션 + 임의 float 편향(B, H, T, S). 잔차 없음."""

    def __init__(self, embed_dims=256, num_heads=8, attn_drop=0.0):
        super().__init__()
        assert embed_dims % num_heads == 0
        self.embed_dims, self.num_heads, self.attn_drop = embed_dims, num_heads, float(attn_drop)
        self.in_proj = nn.Linear(embed_dims, 3 * embed_dims)
        self.out_proj = nn.Linear(embed_dims, embed_dims)
        nn.init.xavier_uniform_(self.in_proj.weight)
        nn.init.zeros_(self.in_proj.bias)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, q, k, v, bias=None):
        B, T, E = q.shape
        S = k.shape[1]
        H, Dh = self.num_heads, E // self.num_heads
        wq, wk, wv = self.in_proj.weight.chunk(3, 0)
        bq, bk, bv = self.in_proj.bias.chunk(3, 0)
        qh = F.linear(q, wq, bq).view(B, T, H, Dh).transpose(1, 2)
        kh = F.linear(k, wk, bk).view(B, S, H, Dh).transpose(1, 2)
        vh = F.linear(v, wv, bv).view(B, S, H, Dh).transpose(1, 2)
        o = _sdpa_bf16(qh, kh, vh, bias, self.attn_drop if self.training else 0.0)
        return self.out_proj(o.transpose(1, 2).reshape(B, T, E))


def detmap_distance(det_xy, map_pts):
    """det_xy (B, Nd, 2) m, map_pts (B, Nm, P, 2) m → D (B, Nd+Nm, Nd+Nm) m. 상류 get_dist 와 같은 정의(점/인스턴스 최소 거리)."""
    dd = torch.cdist(det_xy, det_xy)                                           # 점–점
    B, Nm, P, _ = map_pts.shape
    mp = map_pts.reshape(B, Nm * P, 2)
    dm = torch.cdist(det_xy, mp).view(B, det_xy.shape[1], Nm, P).amin(-1)     # 점–인스턴스
    mm = torch.cdist(mp, mp).view(B, Nm, P, Nm, P).amin(dim=(2, 4))           # 인스턴스–인스턴스(점쌍 최소)
    top = torch.cat([dd, dm], dim=2)
    bot = torch.cat([dm.transpose(1, 2), mm], dim=2)
    return torch.cat([top, bot], dim=1)


@ATTENTION.register_module()
class GeoDetMapAttention(nn.Module):
    """R1: det + map 질의를 한 묶음으로 self-attention(키 = 같은 묶음), 편향 −τ_h(q)·D(q, k).
    query_pos(앵커 임베딩)는 MultiheadFlashAttention 비분리 경로와 같이 q·k 에 더하고, 값은 위치 없는 특징.
    출력 = identity + dropout(A) (MultiheadFlashAttention 의 잔차 규약). det·map 행만 바꾸고 다른 과제 행은 그대로 둔다."""

    def __init__(self, embed_dims=256, num_heads=8, attn_drop=0.1, proj_drop=0.0, query_select=None,
                 tau_bias_init=(0.0, 2.0), **kwargs):
        super().__init__()
        if kwargs:
            raise ValueError(f"GeoDetMapAttention: 알 수 없는 인자 {sorted(kwargs)}")
        self.query_select = list(query_select)
        for m in ("det", "map"):
            if m not in self.query_select:
                raise ValueError(f"GeoDetMapAttention: query_select 에 {m} 이 없다")
        self.mha = GeoBiasMHA(embed_dims, num_heads, attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)
        self.tau = nn.Linear(embed_dims, num_heads)
        self.tau_bias_init = tuple(tau_bias_init)
        self.init_weight()

    def init_weight(self):
        # 통합 디코더 init_weights 가 xavier(가중치 dim>1) 뒤 init_weight() 를 부른다 → 상류 distance_tau 초기화를 다시 건다.
        nn.init.zeros_(self.tau.weight)
        nn.init.uniform_(self.tau.bias, *self.tau_bias_init)
        nn.init.xavier_uniform_(self.mha.in_proj.weight)
        nn.init.zeros_(self.mha.in_proj.bias)
        nn.init.zeros_(self.mha.out_proj.bias)

    def forward(self, query, key=None, value=None, query_pos=None, key_pos=None, num_anchor_cumsum=None,
                geo_anchors=None, **kwargs):
        if geo_anchors is None:
            raise RuntimeError("GeoDetMapAttention: geo_anchors(det_anchor, map_anchor)가 없다 — SparseOneDecoderDNGeo 로 써야 한다")
        det_anchor, map_anchor = geo_anchors
        i_d, i_m = self.query_select.index("det"), self.query_select.index("map")
        sd, ed = int(num_anchor_cumsum[i_d]), int(num_anchor_cumsum[i_d + 1])
        sm, em = int(num_anchor_cumsum[i_m]), int(num_anchor_cumsum[i_m + 1])
        if ed != sm:
            raise ValueError("GeoDetMapAttention: det 구간 바로 뒤가 map 구간이어야 한다")
        if det_anchor.shape[1] != ed - sd or map_anchor.shape[1] != em - sm:
            raise RuntimeError(f"GeoDetMapAttention: 앵커 수 {det_anchor.shape[1]}/{map_anchor.shape[1]} != 구간 {ed - sd}/{em - sm}")
        x = query[:, sd:em]
        pos = query_pos[:, sd:em] if query_pos is not None else None
        qk = x + pos if pos is not None else x
        B = x.shape[0]
        with torch.no_grad():
            D = detmap_distance(det_anchor[..., :2].float(), map_anchor.float().reshape(B, map_anchor.shape[1], -1, 2))
        tau = self.tau(x).permute(0, 2, 1)                         # (B, H, N) — 질의별·헤드별
        bias = -D[:, None] * tau[..., None]                        # (B, H, N, N)
        a = self.mha(qk, qk, x, bias)
        out = query.clone()
        out[:, sd:em] = x + self.proj_drop(a)
        return out


def biased_flash_mha(mfa, q, kv, bias):
    """MultiheadFlashAttention(mfa) 의 가중치로 잔차 없는 A 를 편향과 함께 계산한다(QwenTokenAttn._attn_only 와 같은 값, 편향 0 이면
    커널 차이만큼만 다름). q (B,T,E), kv (B,S,E), bias (B,H,T,S)."""
    fm = mfa.attn
    B, T, E = q.shape
    S = kv.shape[1]
    H = fm.num_heads
    Dh = E // H
    w, b = fm.in_proj_weight, fm.in_proj_bias
    wq, wk, wv = w.chunk(3, 0)
    bq, bk, bv = (b.chunk(3, 0) if b is not None else (None, None, None))
    qh = F.linear(q, wq, bq).view(B, T, H, Dh).transpose(1, 2)
    kh = F.linear(kv, wk, bk).view(B, S, H, Dh).transpose(1, 2)
    vh = F.linear(kv, wv, bv).view(B, S, H, Dh).transpose(1, 2)
    p = fm.inner_attn.dropout_p if mfa.training else 0.0
    o = _sdpa_bf16(qh, kh, vh, bias, p)
    o = fm.out_proj(o.transpose(1, 2).reshape(B, T, E))
    return mfa.dropout_layer(mfa.proj_drop(o))


def teacher_cell_distance(map_pts, l2i):
    """map_pts (B, Nm, P, 2) 라이다 m, l2i (B, 6, 4, 4) 교사 캠 순서 원본 1600×900 투영 → D (B, Nm, 6*180) 칸 단위.
    각 질의의 20 점을 지면(z = GROUND_Z)에 놓고 캠마다 투영, 칸 중심까지 화소 거리 / 칸 크기의 점 최솟값.
    깊이 ≤ MIN_DEPTH 인 점은 그 캠에서 제외(그 캠에 유효 점이 없으면 D_MAX_CELLS). 상한 D_MAX_CELLS."""
    B, Nm, P, _ = map_pts.shape
    GH, GW = TEACHER_GRID
    W, Himg = TEACHER_IMG_WH
    cw, ch = W / GW, Himg / GH
    pts = torch.cat([map_pts, map_pts.new_full((B, Nm, P, 1), GROUND_Z), map_pts.new_ones((B, Nm, P, 1))], -1)
    proj = torch.einsum("bcij,bnpj->bcnpi", l2i.to(pts.dtype), pts)            # (B, 6, Nm, P, 4)
    depth = proj[..., 2]
    valid = depth > MIN_DEPTH
    dz = depth.clamp(min=MIN_DEPTH)
    u = proj[..., 0] / dz
    v = proj[..., 1] / dz
    uc = (torch.arange(GW, device=pts.device, dtype=pts.dtype) + 0.5) * cw
    vc = (torch.arange(GH, device=pts.device, dtype=pts.dtype) + 0.5) * ch
    du = (u[..., None] - uc) / cw                                              # (B,6,Nm,P,GW)
    dv = (v[..., None] - vc) / ch                                              # (B,6,Nm,P,GH)
    d = torch.sqrt(dv[..., :, None] ** 2 + du[..., None, :] ** 2)              # (B,6,Nm,P,GH,GW)
    d = torch.where(valid[..., None, None], d, d.new_full((), float("inf")))
    d = d.amin(dim=3)                                                          # (B,6,Nm,GH,GW)
    d = d.clamp(max=D_MAX_CELLS)
    return d.permute(0, 2, 1, 3, 4).reshape(B, Nm, 6 * GH * GW)
