# 신규(2026-12-03, C2-T 0 단계 = F0 관문): 교사 Gaussian 카메라 렌더를 조건으로 한 MeanFlow 1 단계 '미래 카메라 특징 예측·보정기'.
#   원천 프레임 s 의 실제 FPN 특징(같은 카메라 x1 = F_s, 지면 워프 W(F_s))에서 k/2 초 뒤 목표 프레임 t 의 특징 x0 = F_t 를 예측한다.
#   P3/P3b 와 다른 점: 교사가 학생의 현재 기하(학생이 이미 더 정확: 위치 0.47 m vs 교사 1.07 m)와 경쟁하지 않는다. 실제 과거 카메라 특징이 외관·정밀 위치를 대고,
#   교사 렌더는 '몇 초 뒤 어디에 무엇이 있을지'(교사 1/2/3 s 변위 답·이동/정지·지도 단면)만 댄다 → 교사 오차(≈1 m)는 확산 보정기가 실제 특징으로 고친다.
#   갈래 T / NF(교사 현재 위치만) / S(장면 섞기 교사) / O(교사 0) 는 렌더 입력만 다르고 망·일정·시드가 같다.
"""사용: CUDA_VISIBLE_DEVICES=<g> python tools/c2_temporal/fpred.py <feat_dir> <arm T|NF|S|O> <seed> <out_dir> [--steps N]
출력: <out_dir>/<arm>_s<seed>/{net.pt, held_err.npz(쌍별 오차: 전체·물체·지도 영역), info.json}."""
import argparse, json, os, pickle, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
HELD_PKL = os.path.join(ROOT, "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
# 고정 하이퍼파라미터(사전 등록 — 고르지 않음)
HP = dict(width=256, blocks=6, lr=2e-4, wd=1e-4, steps=8000, batch=12, p_rt_equal=0.75, adapt_p=0.5, warmup=500, temb=64, n_norm=2000)
C, H, W = 256, 16, 44
NR = 11


def load_split(fd, split, arm):
    feat = np.load(os.path.join(fd, f"{split}_feat.npy"), mmap_mode="r")
    pz = np.load(os.path.join(fd, f"{split}_pairs.npz"))
    meta = np.load(os.path.join(fd, f"{split}_meta.npz"))
    rend = None if arm == "O" else np.load(os.path.join(fd, f"{split}_render_{arm}.npy"), mmap_mode="r")
    return feat, pz, meta, rend


def temb(x, d):
    f = torch.exp(torch.arange(d // 2, device=x.device, dtype=torch.float32) * (-np.log(1000.0) / (d // 2)))
    # 수정(2026-12-03 14:2x, 근본 원인): 시각 임베딩 배율 1000 → 1. MeanFlow 표적 u_tgt = v − (t−r)·∂u/∂t 의 JVP 가 sin(1000·f·t) 를 미분해
    #   ∂u/∂t 가 최대 1000 배로 커졌고, T s0 학습 오차가 0.79 → 200 으로 발산했다(it 600–1400). 저주파 임베딩이면 ∂/∂t 가 유계다. 보류 평가 전 중단·재시작.
    a = x[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class Block(nn.Module):
    def __init__(s, w, e):
        super().__init__()
        s.n1, s.c1, s.n2, s.c2 = nn.GroupNorm(32, w), nn.Conv2d(w, w, 3, padding=1), nn.GroupNorm(32, w), nn.Conv2d(w, w, 3, padding=2, dilation=2)
        s.film = nn.Linear(e, 2 * w)

    def forward(s, x, e):
        g, b = s.film(e)[..., None, None].chunk(2, 1)
        h = s.c1(Fn.silu(s.n1(x)))
        h = s.c2(Fn.silu(s.n2(h) * (1 + g) + b))
        return x + h


class Net(nn.Module):
    """u_θ(z, r, t | c), 카메라별(6 캠을 배치 축으로). c = [W(F_s) 256, 워프 유효 1, 교사 렌더 11]. e = [r, t−r, 지평 k] 임베딩."""
    def __init__(s):
        super().__init__()
        w, e = HP["width"], HP["temb"]
        s.inp = nn.Conv2d(C + C + 1 + NR, w, 1)
        s.emb = nn.Sequential(nn.Linear(3 * e, 4 * e), nn.SiLU(), nn.Linear(4 * e, 4 * e))
        s.blocks = nn.ModuleList([Block(w, 4 * e) for _ in range(HP["blocks"])])
        s.out = nn.Sequential(nn.GroupNorm(32, w), nn.SiLU(), nn.Conv2d(w, C, 1))
        nn.init.zeros_(s.out[-1].weight); nn.init.zeros_(s.out[-1].bias)

    def forward(s, z, r, t, c, k):
        e = s.emb(torch.cat([temb(r, HP["temb"]), temb(t - r, HP["temb"]), temb(k / 6.0, HP["temb"])], 1))
        h = s.inp(torch.cat([z, c], 1))
        for b in s.blocks:
            h = b(h, e)
        return s.out(h)


def warp(Fs_all, cam, grid):
    """Fs_all (B,6,C,H,W), cam (B,6,H,W) int, grid (B,6,H,W,2) → (B,6,C,H,W), 유효 (B,6,1,H,W)."""
    B = Fs_all.shape[0]; out = torch.zeros_like(Fs_all)
    for m in range(6):
        src = Fs_all[:, m][:, None].expand(B, 6, C, H, W).reshape(B * 6, C, H, W)
        smp = Fn.grid_sample(src, grid.reshape(B * 6, H, W, 2), align_corners=False).reshape(B, 6, C, H, W)
        sel = (cam == m)[:, :, None]
        out = torch.where(sel, smp, out)
    return out, (cam >= 0)[:, :, None].float()


class Data:
    def __init__(s, fd, split, arm, stats, dev):
        s.feat, pz, s.meta, s.rend = load_split(fd, split, arm)
        s.pairs, s.cam, s.grid = pz["pairs"], pz["cam"], pz["grid"]
        s.mu, s.sd = stats; s.dev = dev; s.arm = arm

    def batch(s, idx):
        pr = s.pairs[idx]
        f = lambda rows: torch.as_tensor(np.stack([s.feat[r] for r in rows]).astype(np.float32), device=s.dev)   # noqa: E731
        Fs, Ft = (f(pr[:, 0]) - s.mu) / s.sd, (f(pr[:, 1]) - s.mu) / s.sd
        cam = torch.as_tensor(s.cam[idx].astype(np.int64), device=s.dev); grid = torch.as_tensor(s.grid[idx].astype(np.float32), device=s.dev)
        Wf, val = warp(Fs, cam, grid)
        if s.rend is None:
            R = torch.zeros((len(idx), 6, NR, H, W), device=s.dev)
        else:
            R = torch.as_tensor(s.rend[idx].astype(np.float32), device=s.dev)
        cnd = torch.cat([Wf * val, val, R], 2)
        k = torch.as_tensor(pr[:, 2], device=s.dev, dtype=torch.float32)
        fl = lambda x: x.reshape((-1,) + x.shape[2:])   # noqa: E731
        return fl(Fs), fl(Ft), fl(cnd), k.repeat_interleave(6), fl(Wf), fl(val)


def norm_stats(fd, seed):
    feat = np.load(os.path.join(fd, "fit_feat.npy"), mmap_mode="r")
    rows = np.random.default_rng(seed).choice(len(feat), min(HP["n_norm"], len(feat)), replace=False)
    x = np.stack([feat[r] for r in sorted(rows)]).astype(np.float32)          # (n,6,C,H,W)
    mu = x.mean((0, 1, 3, 4)); sd = x.std((0, 1, 3, 4)) + 1e-3
    return mu[None, None, :, None, None], sd[None, None, :, None, None]


def train(a, dev):
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    mu, sd = norm_stats(a.feat_dir, 0)                 # 정규화는 갈래·시드 공통(시드 0 표본)
    st = (torch.as_tensor(mu, device=dev), torch.as_tensor(sd, device=dev))
    D = Data(a.feat_dir, "fit", a.arm, st, dev)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / HP["warmup"]) * 0.5 * (1 + np.cos(np.pi * min(i, a.steps) / a.steps)))
    rng = np.random.default_rng(a.seed); n = len(D.pairs); t0 = time.time(); log = []
    for it in range(a.steps):
        idx = np.sort(rng.choice(n, HP["batch"], replace=False))
        x1, x0, c, k, _, _ = D.batch(idx)
        B = x1.shape[0]
        t = torch.rand(B, device=dev); r = torch.rand(B, device=dev)
        t, r = torch.maximum(t, r), torch.minimum(t, r)
        eq = torch.rand(B, device=dev) < HP["p_rt_equal"]; r = torch.where(eq, t, r)
        z = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * x1
        v = x1 - x0
        fn = lambda z_, r_, t_: net(z_, r_, t_, c, k)   # noqa: E731
        u, dudt = torch.func.jvp(fn, (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        tgt = (v - (t - r)[:, None, None, None] * dudt).detach()
        err = ((u - tgt) ** 2).mean((1, 2, 3))
        wgt = 1.0 / (err.detach() + 1e-3) ** HP["adapt_p"]
        loss = (wgt * err).mean()
        if not torch.isfinite(loss):
            raise RuntimeError(f"비유한 손실 it={it}")     # 건너뛰지 않는다
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if it % 200 == 0 or it == a.steps - 1:
            log.append((it, float(err.mean())))
            print(f"[fpred {a.arm} s{a.seed}] it {it} mse {float(err.mean()):.4f} {time.time() - t0:.0f}s", flush=True)
    return net, st, log, time.time() - t0


def region_masks(meta, pairs):
    """목표 프레임 GT 물체(모든 클래스, 40 m 안)·GT 지도 폴리라인(지면) 의 투영 칸(±1 칸 팽창) — 진단·보조 지표."""
    infos = {x["token"]: x for x in pickle.load(open(HELD_PKL, "rb"))["infos"]}   # 프로젝트 내부 info(신뢰)
    om = np.zeros((len(pairs), 6, H, W), bool); mm = np.zeros_like(om)
    for i, (_, t, _) in enumerate(pairs):
        x = infos[str(meta["tokens"][t])]; P = meta["proj"][t]
        pts_o = x["gt_boxes"][np.linalg.norm(x["gt_boxes"][:, :2], axis=1) < 40][:, :3] if len(x["gt_boxes"]) else np.zeros((0, 3))
        pts_m = [np.c_[pl, np.full(len(pl), -1.84)] for v in x["map_annos"].values() for pl in v]
        pts_m = np.concatenate(pts_m) if pts_m else np.zeros((0, 3))
        for pts, M in ((pts_o, om), (pts_m, mm)):
            if not len(pts):
                continue
            X = np.c_[pts, np.ones(len(pts))]
            for n in range(6):
                q = X @ P[n].T; z = q[:, 2]; u = q[:, 0] / np.maximum(z, 1e-3); v = q[:, 1] / np.maximum(z, 1e-3)
                ok = (z > 0.5) & (u >= 0) & (u < 704) & (v >= 0) & (v < 256)
                for du in (-1, 0, 1):
                    for dv in (-1, 0, 1):
                        cu = np.clip((u[ok] // 16).astype(int) + du, 0, W - 1); cv = np.clip((v[ok] // 16).astype(int) + dv, 0, H - 1)
                        M[i, n, cv, cu] = True
    return om, mm


@torch.no_grad()
def evaluate(a, net, st, dev):
    D = Data(a.feat_dir, "held", a.arm, st, dev)
    om, mm = region_masks(D.meta, D.pairs)
    n = len(D.pairs); res = {k: np.zeros(n) for k in ("all", "obj", "map", "copy_all", "warp_all", "copy_obj", "copy_map")}
    net.eval()
    for b0 in range(0, n, 16):
        idx = np.arange(b0, min(n, b0 + 16))
        x1, x0, c, k, Wf, val = D.batch(idx)
        B = x1.shape[0]
        u = net(x1, torch.zeros(B, device=dev), torch.ones(B, device=dev), c, k)
        x0h = x1 - u
        e = ((x0h - x0) ** 2).mean(1).reshape(len(idx), 6, H, W).cpu().numpy()
        ec = ((x1 - x0) ** 2).mean(1).reshape(len(idx), 6, H, W).cpu().numpy()
        ew = (((Wf * val + x1 * (1 - val)) - x0) ** 2).mean(1).reshape(len(idx), 6, H, W).cpu().numpy()
        o, m = om[idx], mm[idx]
        mean_m = lambda x, msk: np.array([x[j][msk[j]].mean() if msk[j].any() else np.nan for j in range(len(idx))])   # noqa: E731
        res["all"][idx] = e.mean((1, 2, 3)); res["copy_all"][idx] = ec.mean((1, 2, 3)); res["warp_all"][idx] = ew.mean((1, 2, 3))
        res["obj"][idx] = mean_m(e, o); res["map"][idx] = mean_m(e, m); res["copy_obj"][idx] = mean_m(ec, o); res["copy_map"][idx] = mean_m(ec, m)
    scene = np.array([str(D.meta["scene"][t]) for t in D.pairs[:, 1]])
    return res, scene, D.pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("feat_dir"); ap.add_argument("arm", choices=["T", "NF", "S", "O"]); ap.add_argument("seed", type=int); ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=HP["steps"])
    a = ap.parse_args()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert cvd in ("0", "2", "3") and (cvd != "0" or os.environ.get("HIPAD_ALLOW_GPU0") == "1"), "GPU 0(HIPAD_ALLOW_GPU0=1)/2/3 만, GPU1 금지"
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    od = os.path.join(a.out, f"{a.arm}_s{a.seed}"); os.makedirs(od, exist_ok=True)
    net, st, log, sec = train(a, dev)
    torch.save(net.state_dict(), os.path.join(od, "net.pt"))
    res, scene, pairs = evaluate(a, net, st, dev)
    np.savez(os.path.join(od, "held_err.npz"), scene=scene, pairs=pairs, **res)
    info = dict(arm=a.arm, seed=a.seed, steps=a.steps, hp=HP, train_seconds=round(sec, 1), log=log,
                smoke=a.steps != HP["steps"], peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), **{f"held_{k}": float(np.nanmean(v)) for k, v in res.items()})
    json.dump(info, open(os.path.join(od, "info.json"), "w"), indent=1)
    print(f"[완료] {a.arm} s{a.seed} 보류 오차 전체 {info['held_all']:.4f} (복사 {info['held_copy_all']:.4f}, 워프 {info['held_warp_all']:.4f}) "
          f"물체 {info['held_obj']:.4f} 지도 {info['held_map']:.4f}")


if __name__ == "__main__":
    main()
