# 신규(2026-12-03): C2-SG — 학생 Gaussian 을 BEV 평면에 EWA(2 차원 Gaussian) 로 렌더한다. 설계 docs/c2_student_gaussian_prereg_20261203.md.
#   좌표 = nuScenes 라이다 프레임(x 오른쪽, y 전방) = 학생 계획·검출 프레임. 격자 64×64, 1 m, x ∈ [−32, 32), y ∈ [−16, 48).
#   상자 → Gaussian 규칙(GT·학생 공통): Σ = R(yaw)·diag(L²/8 + s0², W²/8 + s0²)·R(yaw)ᵀ, s0² = 0.25 m² (1 m 격자에서 보행자가 사라지지 않게).
#   점유 = 1 − Π_i (1 − α_i g_i(x)), 특징 = Σ_i α_i g_i(x) f_i. 모두 미분 가능.
import torch

H = W = 64
X0, Y0, RES = -32.0, -16.0, 1.0
S0SQ = 0.25


def grid(dev):
    xs = X0 + RES * (torch.arange(W, device=dev, dtype=torch.float32) + 0.5)
    ys = Y0 + RES * (torch.arange(H, device=dev, dtype=torch.float32) + 0.5)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], -1).reshape(-1, 2)          # (HW, 2)


def box_cov(L, Wd, c, s):
    """L, Wd, c=cos yaw, s=sin yaw (...,) → (..., 2, 2)."""
    a = L ** 2 / 8 + S0SQ
    b = Wd ** 2 / 8 + S0SQ
    xx = a * c * c + b * s * s
    yy = a * s * s + b * c * c
    xy = (a - b) * c * s
    return torch.stack([torch.stack([xx, xy], -1), torch.stack([xy, yy], -1)], -2)


def render(mu, cov, alpha, feat=None, chunk=None):
    """mu (B,N,2), cov (B,N,2,2), alpha (B,N) ∈ [0,1], feat (B,N,C) → occ (B,1,H,W), F (B,C,H,W) 또는 None."""
    B, N, _ = mu.shape
    g = grid(mu.device)                                       # (P,2)
    det = (cov[..., 0, 0] * cov[..., 1, 1] - cov[..., 0, 1] ** 2).clamp_min(1e-6)
    ia, ib, ic = cov[..., 1, 1] / det, -cov[..., 0, 1] / det, cov[..., 0, 0] / det   # 역행렬 [[ia, ib],[ib, ic]]
    d = g[None, None] - mu[:, :, None, :]                     # (B,N,P,2)
    q = ia[..., None] * d[..., 0] ** 2 + 2 * ib[..., None] * d[..., 0] * d[..., 1] + ic[..., None] * d[..., 1] ** 2
    w = alpha[..., None] * torch.exp(-0.5 * q)                # (B,N,P)
    occ = 1.0 - torch.exp(torch.log1p(-w.clamp(max=1 - 1e-4)).sum(1))   # (B,P)
    occ = occ.reshape(B, 1, H, W)
    F = None
    if feat is not None:
        F = torch.einsum("bnp,bnc->bcp", w, feat).reshape(B, feat.shape[-1], H, W)
    return occ, F


def boxes_occ(boxes, dev="cpu"):
    """boxes: list(길이 B) of (n,7) [x,y,z,L,W,H,yaw] → (B,1,H,W) 점유(α = 1)."""
    B = len(boxes)
    n = max([len(b) for b in boxes] + [1])
    mu = torch.zeros(B, n, 2, device=dev); cov = torch.eye(2, device=dev).expand(B, n, 2, 2).clone(); al = torch.zeros(B, n, device=dev)
    for i, b in enumerate(boxes):
        if len(b) == 0:
            continue
        b = torch.as_tensor(b, dtype=torch.float32, device=dev)
        m = len(b)
        mu[i, :m] = b[:, :2]
        cov[i, :m] = box_cov(b[:, 3], b[:, 4], torch.cos(b[:, 6]), torch.sin(b[:, 6]))
        al[i, :m] = 1.0
    return render(mu, cov, al)[0]


def sample_occ(occ, pts):
    """occ (B,C,H,W), pts (B,C,M,2) 미터 → (B,C,M) 쌍선형 표본(격자 밖 = 0)."""
    gx = (pts[..., 0] - X0) / (W * RES) * 2 - 1
    gy = (pts[..., 1] - Y0) / (H * RES) * 2 - 1
    B, C, M, _ = pts.shape
    gr = torch.stack([gx, gy], -1).reshape(B * C, 1, M, 2)
    v = torch.nn.functional.grid_sample(occ.reshape(B * C, 1, H, W), gr, mode="bilinear", padding_mode="zeros", align_corners=False)
    return v.reshape(B, C, M)
