# 신규(2026-12-03, C2-T 0 단계): 시간 쌍(원천 s = t − k, k ∈ {2, 4, 6} 키프레임 = 1/2/3 s) 의 (1) 원천 특징 → 목표 카메라 지면 사영 워프 격자,
#   (2) 교사 Gaussian 장(원천 시각 교사 답 → 미래 τ = k/2 s 위치 → 목표 라이다 → 목표 6 카메라 EWA splat, stride 16 격자) 을 만든다.
#   갈래: T(교사 미래 답 위치·변위 속도), NF(교사 현재 위치만, 운동 채널 0 = '미래 없음'), S(장면 Sattolo 섞기 교사, 자기 쌍의 자세로 투영), O(0, 파일 없음).
#   원천·목표 자세는 둘 다 관측된 과거→현재라 추론 때도 인과적으로 쓸 수 있다(미래 자차 운동 가정 없음).
"""사용: python tools/c2_temporal/pairs.py <feat_dir> <split> [--max_pairs N]
출력: <feat_dir>/<split>_pairs.npz(src, tgt, k, cam (P,6,16,44) int8, grid (P,6,16,44,2) f16), <split>_render_{T,NF,S}.npy (P,6,11,16,44) f16."""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "teacher_splat_mf")); sys.path.insert(0, os.path.join(ROOT, "tools", "nusc_ggs_rerank"))
from tools.teacher_gauss_future import cam_splat as CS  # noqa: E402
from tools.teacher_gauss_future import future_field as FF  # noqa: E402
import ggs_field as GF  # noqa: E402

KS = (2, 4, 6)
H, W, STRIDE, IW, IH = 16, 44, 16, 704, 256
Z_GROUND = -1.84            # 라이다 지면(P3 등록과 같음)
D_FALLBACK = 30.0           # 지면과 안 만나는 화소(수평선 위) 의 가정 깊이(m)
HZ = json.load(open(os.path.join(ROOT, "results/teacher_gauss_future_20261202/p3/class_height.json")))
GROUP = np.array([0, 0, 0, 0, 0, 4, 2, 2, 1, 3])   # 10 클래스 → 차량·보행자·이륜·콘·방벽
NCH = 10                    # 5 군 + 차선 + 경계 + vx, vy(목표 라이다) + 이동 → render 가 누적 불투명도 1 채널을 더해 11


def build_pairs(meta):
    sc, ts = meta["scene"], meta["timestamp"]
    out = []
    for t in range(len(sc)):
        for k in KS:
            s = t - k
            if s < 0 or sc[s] != sc[t]:
                continue
            dt = ts[t] - ts[s]
            if abs(dt - 0.5 * k) > 0.15 * k:          # 키프레임 누락 장면 방어 — 시간 어긋남은 쌍으로 쓰지 않는다(정의상 다른 τ)
                continue
            out.append((s, t, k))
    return np.array(out, np.int64)


def warp_grid(P_s, P_t, Tg_s, Tg_t):
    """목표 화소 중심 → 지면(또는 30 m) 점 → 원천 라이다 → 원천 카메라. 반환 cam (6,H,W) int8(−1 없음), grid (6,H,W,2) 정규화 [-1,1]."""
    ys, xs = (np.arange(H) + 0.5) * STRIDE, (np.arange(W) + 0.5) * STRIDE
    gx, gy = np.meshgrid(xs, ys)
    rel = np.linalg.inv(Tg_s) @ Tg_t
    cam = np.full((6, H, W), -1, np.int8); grid = np.zeros((6, H, W, 2), np.float32)
    for n in range(6):
        iP = np.linalg.inv(P_t[n].astype(np.float64))
        A = np.einsum("ij,hwj->hwi", iP, np.stack([gx, gy, np.ones_like(gx), np.zeros_like(gx)], -1))
        B = iP @ np.array([0, 0, 0, 1.0])
        d = (Z_GROUND - B[2]) / np.where(np.abs(A[..., 2]) > 1e-9, A[..., 2], 1e-9)
        d = np.where((d > 1.0) & (d < 60.0), d, D_FALLBACK)
        X = A * d[..., None] + B
        Xs = np.einsum("ij,hwj->hwi", rel, X)
        best = np.full((H, W), np.inf)
        for m in [n] + [j for j in range(6) if j != n]:
            q = np.einsum("ij,hwj->hwi", P_s[m].astype(np.float64), Xs)
            z = q[..., 2]; u = q[..., 0] / np.maximum(z, 1e-3); v = q[..., 1] / np.maximum(z, 1e-3)
            ok = (z > 0.5) & (u >= 0) & (u < IW) & (v >= 0) & (v < IH) & (cam[n] < 0)
            cam[n][ok] = m
            grid[n][ok] = np.stack([u[ok] / IW * 2 - 1, v[ok] / IH * 2 - 1], -1)
    return cam, grid


def teacher_scene(tokens):
    fld = FF.nusc_future_field(list(tokens), "D")                  # 물체 8 칸, 원래 칸 순서, 매듭 0/1/2/3 s
    tf = GF.teacher_field(list(tokens))                            # 20 칸(지도 12 칸 포함)
    mk = tf["slot"] == GF.K_OBJ                                   # 지도 칸(무효 칸은 kind 0 이라 slot 으로 가른다)
    assert (mk.sum(1) == 12).all()
    msel = lambda x: x[mk].reshape((len(tokens), 12) + x.shape[2:])   # noqa: E731
    return fld, dict(mean=msel(tf["mean0"]), cov=msel(tf["cov0"]), op=msel(tf["op"]), valid=msel(tf["valid"]), kind=msel(tf["kind"]))


def render_arm(arm, rows_teacher, fld, mp, P_t, rel, k):
    """한 쌍 묶음(B) 렌더. rows_teacher (B,) 교사 행, P_t (B,6,4,4), rel (B,4,4) 원천 라이다→목표 라이다, k (B,)."""
    B = len(rows_teacher); tau = 0.5 * k.astype(np.float64)
    kn = fld["knots"][rows_teacher].astype(np.float64)               # (B,8,4,2)
    if arm == "NF":
        mu = kn[:, :, 0]; vel = np.zeros_like(mu); cov = fld["cov0"][rows_teacher].astype(np.float64)
    else:
        mu = np.stack([FF.future_means(kn[b], np.array([tau[b]]))[:, 0] for b in range(B)])
        lo = np.stack([FF.future_means(kn[b], np.array([max(tau[b] - 0.5, 0.0)]))[:, 0] for b in range(B)])
        hi = np.stack([FF.future_means(kn[b], np.array([tau[b] + 0.5]))[:, 0] for b in range(B)])
        vel = (hi - lo) / np.where(tau > 0.5, 1.0, 0.5 + 0.5)[:, None, None]
        g = fld["grow"][rows_teacher].astype(np.float64)
        cov = fld["cov0"][rows_teacher].astype(np.float64) + ((g * tau[:, None]) ** 2)[..., None, None] * np.eye(2)
    cls = np.clip(fld["cls"][rows_teacher], 0, 9)
    ov = fld["valid"][rows_teacher]; oop = fld["op"][rows_teacher]
    mov = (np.linalg.norm(kn[:, :, 1] - kn[:, :, 0], axis=-1) > 0.5).astype(np.float64) * (arm != "NF")
    zc = np.array(HZ["z"])[cls]; hv = np.array(HZ["h"])[cls] ** 2 / 12
    # 지도 12 칸(시간 불변, 지면)
    mmu = mp["mean"][rows_teacher].astype(np.float64); mcov = mp["cov"][rows_teacher].astype(np.float64)
    mval = mp["valid"][rows_teacher]; mop = mp["op"][rows_teacher]; mkind = mp["kind"][rows_teacher]
    mu_all = np.concatenate([mu, mmu], 1); cov_all = np.concatenate([cov, mcov], 1)
    z_all = np.concatenate([zc, np.full((B, 12), Z_GROUND)], 1); hv_all = np.concatenate([hv, np.full((B, 12), 0.01)], 1)
    feat = np.zeros((B, 20, NCH))
    feat[np.arange(B)[:, None], np.arange(8)[None], GROUP[cls]] = 1.0
    feat[:, 8:, 5] = (mkind == 10); feat[:, 8:, 6] = (mkind == 11)
    op = np.concatenate([oop, mop], 1); valid = np.concatenate([ov, mval], 1)
    m3, c3 = CS.gaussians_3d(torch.as_tensor(mu_all), torch.as_tensor(cov_all), torch.as_tensor(z_all), torch.as_tensor(hv_all))
    R = torch.as_tensor(rel[:, :3, :3]); tr = torch.as_tensor(rel[:, :3, 3])
    m3 = torch.einsum("bij,bkj->bki", R, m3) + tr[:, None]
    c3 = R[:, None] @ c3 @ R[:, None].transpose(-1, -2)
    v2 = torch.einsum("bij,bkj->bki", R[:, :2, :2], torch.as_tensor(vel))
    f = torch.as_tensor(feat); f[:, :8, 7:9] = v2 / 10.0; f[:, :8, 9] = torch.as_tensor(mov)
    uv, cov2, z = CS.project_gaussians(m3, c3, torch.as_tensor(P_t.astype(np.float64)))
    out = CS.render(uv, cov2, z, torch.as_tensor(op.astype(np.float64)), torch.as_tensor(valid), f, H, W, STRIDE)   # (B,6,11,H,W)
    if not torch.isfinite(out).all():
        raise RuntimeError("렌더 비유한")
    return out.float().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("feat_dir"); ap.add_argument("split"); ap.add_argument("--max_pairs", type=int, default=0)
    a = ap.parse_args()
    from probe_hidden_nusc import shuffle_rows
    meta = dict(np.load(os.path.join(a.feat_dir, f"{a.split}_meta.npz")))
    pr = build_pairs(meta)
    if a.max_pairs:
        pr = pr[:a.max_pairs]
    n = len(pr); t0 = time.time()
    print(f"[pairs {a.split}] {n} 쌍 (k=2/4/6: {[(pr[:, 2] == k).sum() for k in KS]})", flush=True)
    cam = np.zeros((n, 6, H, W), np.int8); grid = np.zeros((n, 6, H, W, 2), np.float16)
    P, Tg = meta["proj"], meta["T_global"]
    for i, (s, t, k) in enumerate(pr):
        cam[i], g = warp_grid(P[s], P[t], Tg[s], Tg[t]); grid[i] = g
    print(f"[pairs {a.split}] 워프 격자 {time.time() - t0:.0f}s, 유효 {float((cam >= 0).mean()):.3f}", flush=True)
    tokens = meta["tokens"]; scene = meta["scene"]
    fld, mp = teacher_scene(tokens)
    rows = np.arange(len(tokens))
    shuf = shuffle_rows(scene, rows, seed=0)   # 장면 순환 순열(고정점 0) — P1/P3 S 군과 같은 함수·시드
    assert (scene[shuf] != scene).all(), "섞기 같은 장면"
    np.savez(os.path.join(a.feat_dir, f"{a.split}_pairs.npz"), pairs=pr, cam=cam, grid=grid, shuffle=shuf, smoke=bool(a.max_pairs))
    rel = np.stack([np.linalg.inv(Tg[t]) @ Tg[s] for s, t, _ in pr])
    for arm in ("T", "NF", "S"):
        mm = np.lib.format.open_memmap(os.path.join(a.feat_dir, f"{a.split}_render_{arm}.npy.tmp"), mode="w+", dtype=np.float16, shape=(n, 6, NCH + 1, H, W))
        src_rows = pr[:, 0] if arm != "S" else shuf[pr[:, 0]]
        for b0 in range(0, n, 256):
            sl = slice(b0, min(n, b0 + 256))
            mm[sl] = render_arm("T" if arm == "S" else arm, src_rows[sl], fld, mp, P[pr[sl, 1]], rel[sl], pr[sl, 2])
        mm.flush(); del mm
        os.replace(os.path.join(a.feat_dir, f"{a.split}_render_{arm}.npy.tmp"), os.path.join(a.feat_dir, f"{a.split}_render_{arm}.npy"))
        print(f"[pairs {a.split}] 렌더 {arm} {time.time() - t0:.0f}s", flush=True)
    print("[완료]")


if __name__ == "__main__":
    main()
