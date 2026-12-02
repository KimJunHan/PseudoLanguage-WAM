# 신규(2026-12-02): TGF-C — 교사 생성 3D Gaussian(현재 + 미래 시각)을 카메라 영상면으로 splat(EWA 투영 + 깊이순 알파 합성).
#   docs/teacher_gaussian_perception_meanflow_20261202.md §3.3. 지각 보정기(MeanFlow)의 조건 맵을 만든다. 기존 소스 무수정.
#   입력 projection_mat = 라이다 → 영상 화소 4×4(내부·외부 행렬 + 영상 증강 포함, 학생 metas["projection_mat"] 와 같은 정의).
#   3D Gaussian: 평균 (x, y, z), 공분산 = 수평 2×2(교사 상자 + 거리 오차/확신도 + 미래 성장) ⊕ 높이 분산(클래스 높이²/12).
#   EWA: μ' = π(Pμ), Σ' = J Σ Jᵀ + 0.3² I(화소 저역 필터, 3DGS 관례), J = ∂π/∂X = (1/z)[[1, 0, −u], [0, 1, −v]]·P[:3, :3].
#   렌더(화소 p): w_k = min(α_k exp(−½ dᵀΣ'⁻¹d), 0.99)·(z_k > near)·valid_k, 깊이 오름차순 앞→뒤 합성 → 채널 특징 F(p) = Σ_k f_k w_k Π_{j<k}(1 − w_j).
import torch

NEAR = 0.5
ALPHA_MAX = 0.99
LOWPASS = 0.3


def project_gaussians(mean3, cov3, proj):
    """mean3 (B, K, 3), cov3 (B, K, 3, 3), proj (B, N, 4, 4) → uv (B, N, K, 2), cov2 (B, N, K, 2, 2), z (B, N, K)."""
    ones = torch.ones_like(mean3[..., :1])
    Xh = torch.cat([mean3, ones], -1)                                   # (B,K,4)
    q = torch.einsum("bnij,bkj->bnki", proj, Xh)                        # (B,N,K,4)
    z = q[..., 2]
    zc = z.clamp_min(1e-3)
    uv = q[..., :2] / zc[..., None]
    M = proj[:, :, None, :3, :3]                                        # (B,N,1,3,3)
    J0 = torch.zeros(uv.shape[:-1] + (2, 3), dtype=mean3.dtype, device=mean3.device)
    J0[..., 0, 0] = 1.0; J0[..., 1, 1] = 1.0
    J0[..., 0, 2] = -uv[..., 0]; J0[..., 1, 2] = -uv[..., 1]
    J = (J0 / zc[..., None, None]) @ M                                  # (B,N,K,2,3)
    cov2 = J @ cov3[:, None] @ J.transpose(-1, -2)
    cov2 = cov2 + (LOWPASS ** 2) * torch.eye(2, dtype=mean3.dtype, device=mean3.device)
    return uv, cov2, z


def render(uv, cov2, z, op, valid, feat, H, W, stride):
    """화소 격자(특징 맵 해상도 H×W, 화소 중심 = (i + 0.5)·stride) 에서 앞→뒤 합성.
    op (B, K), valid (B, K) bool, feat (B, K, C) → (B, N, C + 1, H, W) [합성 특징 C, 누적 불투명도 A]."""
    B, N, K, _ = uv.shape
    dev, dt = uv.device, uv.dtype
    ys = (torch.arange(H, device=dev, dtype=dt) + 0.5) * stride
    xs = (torch.arange(W, device=dev, dtype=dt) + 0.5) * stride
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    pix = torch.stack([gx, gy], -1).reshape(1, 1, 1, H * W, 2)
    order = torch.argsort(torch.where(valid[:, None] & (z > NEAR), z, torch.full_like(z, 1e9)), -1)   # (B,N,K) 깊이 오름차순
    g = lambda x: torch.gather(x, 2, order.reshape(order.shape + (1,) * (x.dim() - 3)).expand(order.shape + x.shape[3:]))  # noqa: E731
    uv, cov2, z = g(uv), g(cov2), g(z)
    opn = torch.gather(op[:, None].expand(B, N, K), 2, order)
    vn = torch.gather(valid[:, None].expand(B, N, K), 2, order) & (z > NEAR)
    fn = torch.gather(feat[:, None].expand(B, N, K, feat.shape[-1]), 2, order[..., None].expand(B, N, K, feat.shape[-1]))
    d = pix - uv[:, :, :, None, :]                                       # (B,N,K,P,2)
    a, b, c = cov2[..., 0, 0, None], cov2[..., 0, 1, None], cov2[..., 1, 1, None]
    det = (a * c - b * b).clamp_min(1e-9)
    m = (c * d[..., 0] ** 2 - 2 * b * d[..., 0] * d[..., 1] + a * d[..., 1] ** 2) / det
    w = (opn[..., None] * torch.exp(-0.5 * m)).clamp(max=ALPHA_MAX) * vn[..., None].to(dt)   # (B,N,K,P)
    one_m = 1.0 - w
    trans = torch.cumprod(torch.cat([torch.ones_like(one_m[:, :, :1]), one_m[:, :, :-1]], 2), 2)
    wt = w * trans
    F = torch.einsum("bnkp,bnkc->bncp", wt, fn)
    A = 1.0 - torch.prod(one_m, 2)                                       # (B,N,P)
    return torch.cat([F, A[:, :, None]], 2).reshape(B, N, -1, H, W)


def gaussians_3d(mean2, cov2h, zc, hvar):
    """수평 2D Gaussian(라이다 x, y) + 높이 중심 zc (B,K)·분산 hvar (B,K) → 3D (B,K,3), (B,K,3,3)."""
    mean3 = torch.cat([mean2, zc[..., None]], -1)
    cov3 = torch.zeros(mean2.shape[:-1] + (3, 3), dtype=mean2.dtype, device=mean2.device)
    cov3[..., :2, :2] = cov2h
    cov3[..., 2, 2] = hvar
    return mean3, cov3
