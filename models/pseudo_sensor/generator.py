# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 생성기.
#   입력 = QwenTokenAttn 의 기존 사영(1536→512→256→LayerNorm) + 유형 임베딩을 지난 **언어 토큰** (B, L=2369, 256).
#   48×48 BEV 쿼리(±51.2 m, 센서 토큰 비교와 같은 격자)가 언어 토큰만 교차 어텐션으로 읽어(변형 B; 카메라 특징 없음)
#   BEV 토큰 (B, 2304, 256)을 만들고, 두 머리가 (i) LiDAR 가시·물체 점유 + 높이(최대·평균 z), (ii) 레이더 점유 +
#   자차 보상 2D 속도를 예측한다(정답 = targets.py, 실제 센서는 학습 정답으로만).
#   생성된 BEV 토큰은 같은 교차 어텐션 자리(디코더 qwen_attn)의 K/V 로 되돌아간다(compose_kv):
#     augment(기본): K/V = [언어 2,369 ; 가상 센서 2,304] — 디코더가 두 종류를 모두 본다.
#     replace       : K/V = [가상 센서 2,304] — 언어 → 가상 센서 → 주행 경로만 남긴다(경로 순수성 절제).
#   변형 C(use_camera=True): 생성기 K/V 에 카메라 FPN 최저 해상도(stride 32) 토큰 6×8×22 = 1,056 개를 더한다
#     (카메라 번호 임베딩 + 화소 광선 방위의 사인 임베딩). "언어만으로도 3D 를 만드는가"(B)의 상한 참고용.
#   평가 전용 절제 eval_kv_drop: "pseudo"(가상 센서 토큰 빼기) / "language"(언어 토큰 빼기). 학습 중에는 쓸 수 없다.
#   계산: 어텐션은 F.scaled_dot_product_attention(fp32 에서 메모리 효율 커널) — 디코더 밖, auto_fp16 구간 밖이라 fp32.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import BaseModule
from mmdet.models import BACKBONES

from ..common.layers import gen_sineembed_for_position
from .targets import TARGET_CHANNELS, DEFAULT_BEV_RANGE, DEFAULT_GRID

__all__ = ["PseudoSensorBEVGenerator", "sigmoid_focal_loss"]

LIDAR_OUT = ("lidar_any", "lidar_obj", "lidar_zmax", "lidar_zmean")
RADAR_OUT = ("radar_occ", "radar_vx", "radar_vy")
_OCC_PRIOR = 0.1


def sigmoid_focal_loss(logits, target, alpha=0.25, gamma=2.0):
    """원소별 sigmoid focal loss(합계 전). mmdet FocalLoss(use_sigmoid) 와 같은 식."""
    p = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p_t = p * target + (1 - p) * (1 - target)
    a_t = alpha * target + (1 - alpha) * (1 - target)
    return a_t * (1 - p_t).pow(gamma) * ce


class _XAttnBlock(nn.Module):
    """BEV 쿼리 ← K/V 교차 어텐션 → 3×3 깊이별 합성곱(BEV 이웃 섞기) → FFN. 전부 pre-norm 잔차."""

    def __init__(self, C, num_heads, ffn_ratio, grid, dropout):
        super().__init__()
        self.C, self.h, self.grid, self.dropout = C, num_heads, grid, dropout
        self.norm_q, self.norm_kv = nn.LayerNorm(C), nn.LayerNorm(C)
        self.q, self.k, self.v, self.o = (nn.Linear(C, C) for _ in range(4))
        self.norm_c = nn.LayerNorm(C)
        self.dw = nn.Conv2d(C, C, 3, padding=1, groups=C)
        self.pw = nn.Linear(C, C)
        self.norm_f = nn.LayerNorm(C)
        self.ffn = nn.Sequential(nn.Linear(C, C * ffn_ratio), nn.GELU(), nn.Linear(C * ffn_ratio, C))

    def forward(self, x, pos, kv, kv_mask):
        B, L, C = x.shape
        H, W = self.grid
        q = self.q(self.norm_q(x + pos)).view(B, L, self.h, C // self.h).transpose(1, 2)
        kvn = self.norm_kv(kv)
        k = self.k(kvn).view(B, -1, self.h, C // self.h).transpose(1, 2)
        v = self.v(kvn).view(B, -1, self.h, C // self.h).transpose(1, 2)
        am = None if kv_mask is None else kv_mask[:, None, None, :]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=am, dropout_p=self.dropout if self.training else 0.0)
        x = x + self.o(a.transpose(1, 2).reshape(B, L, C))
        c = self.norm_c(x).transpose(1, 2).reshape(B, C, H, W)
        x = x + self.pw(F.gelu(self.dw(c)).flatten(2).transpose(1, 2))
        return x + self.ffn(self.norm_f(x))


@BACKBONES.register_module()
class PseudoSensorBEVGenerator(BaseModule):
    """언어 토큰(사영 뒤 256 차원) → 가상 LiDAR/레이더 BEV 토큰 + 예측.

    Args:
        kv_mode: "augment" | "replace" — 디코더 K/V 구성(위 머리 주석).
        use_camera: 변형 C(카메라 토큰도 읽음). False = 변형 B(언어만, 주장).
        detach_language: True 면 생성기 손실이 언어 사영으로 흐르지 않는다(기본 False — 사영이 3D 를 담도록 배우는 것이 목적).
        loss_weights: 손실 가중치(작게 — 검출·계획 손실 합 ~35 대비 초기 합 ~1).
        pseudo_type_id: 합친 K/V 에서 가상 센서 토큰의 유형 번호(언어 0..6 다음 = 7). 기록용(사영 임베딩은 이 모듈이 따로 더한다).
        eval_kv_drop: None | "pseudo" | "language" — 평가 전용 절제.
    """

    def __init__(self, embed_dims=256, num_heads=8, num_layers=2, ffn_ratio=4, dropout=0.0,
                 grid=DEFAULT_GRID, bev_range=DEFAULT_BEV_RANGE, pos_dim=256,
                 kv_mode="augment", use_camera=False, num_cams=6, detach_language=False,
                 loss_weights=None, focal_alpha=0.25, focal_gamma=2.0, pseudo_type_id=7,
                 eval_kv_drop=None, distill_sensors=None, init_cfg=None):
        super().__init__(init_cfg)
        if kv_mode not in ("augment", "replace"):
            raise ValueError(f"PseudoSensorBEVGenerator: kv_mode {kv_mode!r} (augment|replace)")
        if eval_kv_drop not in (None, "pseudo", "language"):
            raise ValueError(f"PseudoSensorBEVGenerator: eval_kv_drop {eval_kv_drop!r}")
        if kv_mode == "replace" and eval_kv_drop is not None:
            raise ValueError("replace 모드에서는 eval_kv_drop 을 쓸 수 없다(K/V 에 언어 토큰이 없다)")
        C = int(embed_dims)
        self.C, self.grid = C, (int(grid[0]), int(grid[1]))
        self.bev_range = tuple(float(v) for v in bev_range)
        self.kv_mode, self.use_camera, self.num_cams = kv_mode, bool(use_camera), int(num_cams)
        self.detach_language = bool(detach_language)
        self.pseudo_type_id = int(pseudo_type_id)
        self.eval_kv_drop = eval_kv_drop
        self.focal_alpha, self.focal_gamma = float(focal_alpha), float(focal_gamma)
        lw = dict(lidar_occ=0.5, lidar_height=0.1, radar_occ=0.5, radar_vel=0.1, distill=0.5)
        if loss_weights:
            bad = set(loss_weights) - set(lw)
            if bad:
                raise ValueError(f"PseudoSensorBEVGenerator: 알 수 없는 손실 가중치 {sorted(bad)}")
            lw.update(loss_weights)
        self.loss_weights = lw
        H, W = self.grid
        self.num_tokens = H * W
        # 칸 중심 정규화 좌표(행 우선, SensorBEVTokenizer 와 같은 규약) — 상수라 체크포인트에 넣지 않는다.
        #   register_buffer(persistent=False) 는 mmcv save_checkpoint(get_state_dict 가 _buffers 를 직접 훑음)에 그대로 저장돼
        #   strict 적재에서 unexpected key 가 된다(스모크 실측) → 등록하지 않은 상수로 두고 쓸 때 장치를 맞춘다.
        iy, ix = torch.meshgrid(torch.arange(H, dtype=torch.float32), torch.arange(W, dtype=torch.float32), indexing="ij")
        self._cell_centers = torch.stack([(ix + 0.5) / W, (iy + 0.5) / H], -1).reshape(-1, 2)
        self.pos_dim = int(pos_dim)
        self.pos_mlp = nn.Sequential(nn.Linear(self.pos_dim, C), nn.ReLU(inplace=True), nn.Linear(C, C))
        self.query_embed = nn.Parameter(torch.zeros(self.num_tokens, C))
        nn.init.trunc_normal_(self.query_embed, std=0.02)
        self.layers = nn.ModuleList([_XAttnBlock(C, num_heads, ffn_ratio, self.grid, dropout) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(C)
        self.lidar_head = nn.Sequential(nn.Linear(C, C), nn.GELU(), nn.Linear(C, len(LIDAR_OUT)))
        self.radar_head = nn.Sequential(nn.Linear(C, C), nn.GELU(), nn.Linear(C, len(RADAR_OUT)))
        b = -math.log((1 - _OCC_PRIOR) / _OCC_PRIOR)
        with torch.no_grad():
            self.lidar_head[-1].bias.zero_(); self.lidar_head[-1].bias[:2] = b
            self.radar_head[-1].bias.zero_(); self.radar_head[-1].bias[0] = b
        # 디코더로 되돌아가는 가상 센서 토큰의 유형 임베딩(0 초기화 — 언어 유형 임베딩과 같은 자리·같은 규약).
        self.token_type_embed = nn.Parameter(torch.zeros(1, C))
        if self.use_camera:
            self.cam_proj = nn.Sequential(nn.Linear(C, C), nn.LayerNorm(C))
            self.cam_embed = nn.Parameter(torch.zeros(self.num_cams, C))
            self.cam_ray_mlp = nn.Sequential(nn.Linear(self.pos_dim, C), nn.ReLU(inplace=True), nn.Linear(C, C))
        # 선택(기본 끔): LiDAR/레이더 토큰 모델의 BEV 토큰으로 특징 증류 — 감독 대상 센서별 선형 어댑터.
        self.distill_sensors = list(distill_sensors or [])
        if self.distill_sensors:
            self.distill_adapters = nn.ModuleDict({s: nn.Linear(C, C) for s in self.distill_sensors})

    # ---------------------------------------------------------------- 좌표
    @property
    def cell_centers(self):
        dev = self.query_embed.device
        if self._cell_centers.device != dev:
            self._cell_centers = self._cell_centers.to(dev)
        return self._cell_centers

    def cell_centers_metric(self):
        x0, y0, x1, y1 = self.bev_range
        c = self.cell_centers
        return torch.stack([x0 + c[:, 0] * (x1 - x0), y0 + c[:, 1] * (y1 - y0)], -1)

    def bev_pos(self):
        return self.pos_mlp(gen_sineembed_for_position(self.cell_centers, self.pos_dim))   # (L, C)

    # ---------------------------------------------------------------- 카메라(변형 C)
    def camera_tokens(self, cam_feat, projection_mat, image_wh):
        """cam_feat (B, N, C, h, w) FPN 한 수준, projection_mat (B, N, 4, 4) lidar2img(증강 반영), image_wh (B, N, 2)
        → (B, N*h*w, C). 화소 중심 광선의 수평 방향(LiDAR 좌표 단위벡터)을 사인 임베딩해 더한다(깊이 정보는 넣지 않는다)."""
        B, N, C, h, w = cam_feat.shape
        if N != self.num_cams or C != self.C:
            raise ValueError(f"camera_tokens: {tuple(cam_feat.shape)} (num_cams {self.num_cams}, C {self.C})")
        dev = cam_feat.device
        tok = self.cam_proj(cam_feat.permute(0, 1, 3, 4, 2).reshape(B, N, h * w, C).float())
        with torch.no_grad():
            wh = image_wh.reshape(B, N, 1, 2).double()
            jj, ii = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float64),
                                    torch.arange(w, device=dev, dtype=torch.float64), indexing="ij")
            uv = torch.stack([(ii + 0.5) / w, (jj + 0.5) / h], -1).reshape(1, 1, h * w, 2) * wh  # 화소
            Pinv = torch.linalg.inv(projection_mat.double())                                    # img → lidar
            pts = []
            for d in (1.0, 10.0):
                hom = torch.cat([uv * d, torch.full_like(uv[..., :1], d), torch.ones_like(uv[..., :1])], -1)
                pts.append(torch.einsum("bnij,bnkj->bnki", Pinv, hom)[..., :3])
            ray = pts[1] - pts[0]
            dxy = F.normalize(ray[..., :2], dim=-1)
            ray01 = ((dxy + 1) / 2).float()                                                     # (B,N,hw,2) ∈ [0,1]
        tok = tok + self.cam_ray_mlp(gen_sineembed_for_position(ray01, self.pos_dim)) + self.cam_embed[None, :, None]
        return tok.reshape(B, N * h * w, C)

    # ---------------------------------------------------------------- 순전파
    def forward(self, lang_kv, lang_mask=None, cam_tokens=None):
        """lang_kv (B, L, C) fp32, lang_mask (B, L) 1=유효, cam_tokens (B, M, C) 또는 None.
        반환 dict: tokens (B, H*W, C) (유형 임베딩 전), lidar (B, 4, H, W), radar (B, 3, H, W)
          (점유 채널은 logit, 회귀 채널은 m / m·s⁻¹)."""
        if self.use_camera != (cam_tokens is not None):
            raise ValueError(f"PseudoSensorBEVGenerator: use_camera={self.use_camera} 인데 cam_tokens "
                             f"{'있음' if cam_tokens is not None else '없음'}")
        kv = lang_kv.detach() if self.detach_language else lang_kv
        kv = kv.float()
        B = kv.shape[0]
        mask = None
        if lang_mask is not None and not bool(lang_mask.bool().all()):
            mask = lang_mask.bool()
        if cam_tokens is not None:
            kv = torch.cat([kv, cam_tokens.float()], 1)
            if mask is not None:
                mask = torch.cat([mask, mask.new_ones(B, cam_tokens.shape[1])], 1)
        pos = self.bev_pos()[None]
        x = self.query_embed[None].expand(B, -1, -1)
        for blk in self.layers:
            x = blk(x, pos, kv, mask)
        x = self.out_norm(x)
        H, W = self.grid
        lidar = self.lidar_head(x).transpose(1, 2).reshape(B, len(LIDAR_OUT), H, W)
        radar = self.radar_head(x).transpose(1, 2).reshape(B, len(RADAR_OUT), H, W)
        return dict(tokens=x, lidar=lidar, radar=radar)

    def compose_kv(self, lang_kv, lang_mask, lang_type, tokens):
        """디코더 qwen_attn 자리로 들어갈 (kv, mask, type). kv 는 이미 사영된 256 차원(PseudoSensorTokenAttn 이 그대로 쓴다)."""
        B = tokens.shape[0]
        ps = tokens + self.token_type_embed.to(tokens.dtype)
        ps_mask = torch.ones(B, ps.shape[1], dtype=torch.uint8, device=ps.device)
        ps_type = torch.full((B, ps.shape[1]), self.pseudo_type_id, dtype=torch.long, device=ps.device)
        drop = self.eval_kv_drop
        if drop is not None and self.training:
            raise RuntimeError("eval_kv_drop 은 평가 전용이다(학습 중 사용 금지)")
        if self.kv_mode == "replace" or drop == "language":
            return ps, ps_mask, ps_type
        lm = lang_mask.to(torch.uint8) if lang_mask is not None else \
            torch.ones(lang_kv.shape[:2], dtype=torch.uint8, device=ps.device)
        lt = lang_type.long() if lang_type is not None else torch.zeros(lang_kv.shape[:2], dtype=torch.long, device=ps.device)
        if drop == "pseudo":
            return lang_kv.to(ps.dtype), lm, lt
        return torch.cat([lang_kv.to(ps.dtype), ps], 1), torch.cat([lm, ps_mask], 1), torch.cat([lt, ps_type], 1)

    # ---------------------------------------------------------------- 손실
    def _focal(self, logit, tgt):
        npos = tgt.sum().clamp(min=1.0)
        return sigmoid_focal_loss(logit, tgt, self.focal_alpha, self.focal_gamma).sum() / npos

    @staticmethod
    def _masked_l1(pred, tgt, m):
        """m (B,1,H,W) 0/1. 칸당 채널 평균 L1 을 점유 칸 수로 나눈다(점유 칸이 없으면 0 — 기울기 그래프는 유지)."""
        n = m.sum()
        return ((pred - tgt).abs().mean(1, keepdim=True) * m).sum() / n.clamp(min=1.0)

    def loss(self, out, target):
        """target (B, 7, H, W) (targets.TARGET_CHANNELS 순서). 반환 손실 dict(키에 'loss' 포함 → mmdet 합산)."""
        exp = (out["lidar"].shape[0], len(TARGET_CHANNELS)) + self.grid
        if tuple(target.shape) != exp:
            raise ValueError(f"가상 센서 정답 {tuple(target.shape)} != {exp}")
        t = target.float()
        lid, rad = out["lidar"].float(), out["radar"].float()
        w = self.loss_weights
        any_m, rad_m = t[:, 0:1], t[:, 4:5]
        losses = {
            "pseudo_loss_lidar_occ": w["lidar_occ"] * 0.5 * (self._focal(lid[:, 0], t[:, 0]) + self._focal(lid[:, 1], t[:, 1])),
            "pseudo_loss_lidar_height": w["lidar_height"] * self._masked_l1(lid[:, 2:4], t[:, 2:4], any_m),
            "pseudo_loss_radar_occ": w["radar_occ"] * self._focal(rad[:, 0], t[:, 4]),
            "pseudo_loss_radar_vel": w["radar_vel"] * self._masked_l1(rad[:, 1:3], t[:, 5:7], rad_m),
        }
        return losses

    def loss_distill(self, tokens, teacher_tokens):
        """teacher_tokens: {센서: (B, H*W, C)} (동결 센서 토큰 모델의 BEV 토큰, 같은 격자·행 우선). 1 − cos 평균."""
        losses = {}
        for s, tt in teacher_tokens.items():
            if s not in self.distill_sensors:
                raise KeyError(f"distill 센서 {s} 가 distill_sensors {self.distill_sensors} 에 없다")
            if tt.shape != tokens.shape:
                raise ValueError(f"distill {s}: 교사 {tuple(tt.shape)} != 생성 {tuple(tokens.shape)}")
            cos = F.cosine_similarity(self.distill_adapters[s](tokens.float()), tt.float().detach(), dim=-1)
            losses[f"pseudo_loss_distill_{s}"] = self.loss_weights["distill"] * (1 - cos).mean()
        return losses

    @staticmethod
    def decode(out):
        """예측 → 정답과 같은 7 채널 (B, 7, H, W): 점유 = 확률, 회귀 = 값."""
        lid, rad = out["lidar"].float(), out["radar"].float()
        return torch.cat([lid[:, 0:2].sigmoid(), lid[:, 2:4], rad[:, 0:1].sigmoid(), rad[:, 1:3]], 1)
