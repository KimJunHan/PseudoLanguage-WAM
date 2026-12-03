# 신규(2026-12-03): C2-SG — 학생이 Gaussian 을 만들고(교사 기하 = 조건), BEV 로 렌더, MeanFlow 1 스텝으로 미래 장면(1/2/3 s 점유)과
#   자차 궤적을 함께 예측하고, 그 예측으로 배포 디코더의 16 후보를 재채점(궤적 보정)한다. 설계·사전 등록 docs/c2_student_gaussian_prereg_20261203.md.
#   학생 인지·계획 디코더는 동결(배포 MCMC SFT EMA 시드 s 기록) → 인지 지표는 구성상 동일. 기존 소스 무수정.
"""사용: python tools/c2_sg/sg.py --arm T|S|O|NG --seed s [--steps N] [--smoke]
군: T = 실제 교사 조건, S = 장면 단위 섞은 교사(shuffle_rows 시드 0; 토큰·기하 모두 공여 장면), O = 교사 조건 없음(교차 주의·조건 벡터 경로 제거),
    NG = 실제 교사, 렌더 없음(학생 Gaussian 을 평균 풀링 벡터로만; 진단).
산출 results/c2_sg_20261203/<arm>_s<seed>/{held.npz, info.json}"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "teacher_splat_mf"))
from probe_hidden_nusc import shuffle_rows  # noqa: E402
from tools.c2_sg import splat as SP  # noqa: E402

OUT = os.environ.get("C2SG_OUT", os.path.join(ROOT, "results/c2_sg_20261203"))
HP = dict(D=128, C=16, width=96, blocks=6, temb=64, lr=3e-4, wd=1e-4, steps=6000, batch=32, warmup=300, p_rt_equal=0.75,
          adapt_p=0.5, w_aux=float(os.environ.get("C2SG_WAUX", "1.0")), w_act=1.0, K_eval=4)
W1 = [0.0, 0.5, 1.0, 2.0, 4.0]
W2 = [0.0, 0.25, 0.5, 1.0, 2.0]
COL_TOL = 0.0001
WT = np.array([(1 / 3) * ((t <= 1) / 2 + (t <= 3) / 4 + (t <= 5) / 6) for t in range(6)])


def temb(x, d):
    f = torch.exp(torch.arange(d // 2, device=x.device, dtype=torch.float32) * (-np.log(1000.0) / (d // 2)))
    a = x[:, None] * f[None]                       # 배율 1(C2-T 수정 1 과 같은 이유: JVP 유계)
    return torch.cat([a.sin(), a.cos()], 1)


class Block(nn.Module):
    def __init__(s, w, e):
        super().__init__()
        s.n1, s.c1, s.n2, s.c2 = nn.GroupNorm(16, w), nn.Conv2d(w, w, 3, padding=1), nn.GroupNorm(16, w), nn.Conv2d(w, w, 3, padding=2, dilation=2)
        s.film = nn.Linear(e, 2 * w)

    def forward(s, x, e):
        g, b = s.film(e)[..., None, None].chunk(2, 1)
        h = s.c1(Fn.silu(s.n1(x)))
        h = s.c2(Fn.silu(s.n2(h) * (1 + g) + b))
        return x + h


class Model(nn.Module):
    def __init__(s, arm):
        super().__init__()
        D, C, w, e = HP["D"], HP["C"], HP["width"], HP["temb"]
        s.arm = arm
        s.use_t = arm in ("T", "S", "NG")
        s.ag = nn.Sequential(nn.Linear(11 + 1 + 6 + 12, D), nn.SiLU(), nn.Linear(D, D), nn.LayerNorm(D))
        s.op = nn.Linear(D, 1); nn.init.zeros_(s.op.weight); nn.init.zeros_(s.op.bias)     # 불투명도 = 학생 토큰(교사 주의 전)만
        if s.use_t:
            s.t_tok = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, D))
            s.t_geo = nn.Sequential(nn.Linear(11, D), nn.SiLU(), nn.Linear(D, D))
            s.t_kind = nn.Embedding(13, D)
            s.t_type = nn.Parameter(torch.zeros(2, D))
            s.att = nn.MultiheadAttention(D, 4, batch_first=True)
            s.gate = nn.Parameter(torch.zeros(1))
            s.gate_c = nn.Parameter(torch.zeros(1))      # 수정(16:2x 스모크): 조건 벡터도 게이트(초기 0) — 교사 경로 전부가 0 에서 출발
            s.t_pool = nn.Sequential(nn.Linear(D, 4 * e), nn.SiLU(), nn.Linear(4 * e, 4 * e))
        s.geo = nn.Linear(D, 2 + 2 + 1 + C); nn.init.zeros_(s.geo.weight); nn.init.zeros_(s.geo.bias)
        s.fC = nn.Linear(D, C)
        s.emb = nn.Sequential(nn.Linear(2 * e + 33, 4 * e), nn.SiLU(), nn.Linear(4 * e, 4 * e))
        cin = 3 + (1 + C if arm != "NG" else 0) + 2
        s.inp = nn.Conv2d(cin, w, 1)
        if arm == "NG":
            s.ng = nn.Linear(D, 4 * e)
        s.blocks = nn.ModuleList([Block(w, 4 * e) for _ in range(HP["blocks"])])
        s.out = nn.Sequential(nn.GroupNorm(16, w), nn.SiLU(), nn.Conv2d(w, 3, 1))
        nn.init.zeros_(s.out[-1].weight); nn.init.zeros_(s.out[-1].bias)
        s.act = nn.Sequential(nn.Linear(w + 12 + 4 * e, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 12))
        nn.init.zeros_(s.act[-1].weight); nn.init.zeros_(s.act[-1].bias)
        g = SP.grid("cpu").reshape(SP.H, SP.W, 2).permute(2, 0, 1) / 32.0
        s.register_buffer("coord", g)

    def scene(s, b):
        """학생 Gaussian → (occ0 (B,1,H,W), F (B,C,H,W), 조건 벡터 (B,4e), 풀링 학생 토큰 (B,D))."""
        anc, conf, am = b["anc"], b["conf"], b["amask"]
        mo = (b["mcls"] / b["mcls"].sum(-1, keepdim=True).clamp_min(1e-6))[..., None, None] * b["mreg"]
        mo = mo.sum(2)[:, :, [1, 3, 5]].reshape(anc.shape[0], anc.shape[1], 6) / 20.0      # 학생 운동 1/2/3 s 기대 변위
        x = torch.cat([anc[..., :2] / 50, anc[..., 2:3] / 5, anc[..., 3:6], anc[..., 6:8], anc[..., 8:11] / 10], -1)
        h = s.ag(torch.cat([x, conf[..., None], b["mcls"], mo, mo], -1))
        logit_c = torch.log(conf.clamp(1e-4, 1 - 1e-4)) - torch.log1p(-conf.clamp(1e-4, 1 - 1e-4))
        alpha = torch.sigmoid(logit_c + s.op(h)[..., 0]) * am
        cvec = None
        if s.use_t:
            kt = torch.cat([s.t_tok(b["tok"]) + s.t_type[0], s.t_geo(b["geo"]) + s.t_kind(b["kind"]) + s.t_type[1]], 1)
            kpm = torch.cat([torch.zeros_like(b["valid"][:, :1]).expand(-1, b["tok"].shape[1]), ~b["valid"]], 1)
            a, _ = s.att(h, kt, kt, key_padding_mask=kpm, need_weights=False)
            h = h + torch.tanh(s.gate) * a
            cvec = torch.tanh(s.gate_c) * s.t_pool((kt * (~kpm)[..., None]).sum(1) / (~kpm).sum(1, keepdim=True).clamp_min(1))
        o = s.geo(h)
        dmu = 2.0 * torch.tanh(o[..., :2]); dls = 0.5 * torch.tanh(o[..., 2:4]); dth = 0.3 * torch.tanh(o[..., 4])
        th = torch.atan2(anc[..., 6], anc[..., 7]) + dth
        L = torch.exp(anc[..., 3].clamp(max=5.0) + dls[..., 0]); Wd = torch.exp(anc[..., 4].clamp(max=5.0) + dls[..., 1])
        mu = anc[..., :2] + dmu
        cov = SP.box_cov(L, Wd, torch.cos(th), torch.sin(th))
        f = s.fC(h) + o[..., 5:]
        hp = (h * am[..., None]).sum(1) / am.sum(1, keepdim=True).clamp_min(1)
        if s.arm == "NG":
            return None, None, cvec, hp, (mu, cov, alpha)
        occ, F = SP.render(mu, cov, alpha, f)
        return occ, F, cvec, hp, (mu, cov, alpha)

    def u(s, zi, za, r, t, occ, F, cvec, hp, x0e):
        e = torch.cat([temb(r, HP["temb"]), temb(t - r, HP["temb"]), x0e], 1)
        e = s.emb(e)
        if cvec is not None:
            e = e + cvec
        if s.arm == "NG":
            e = e + s.ng(hp)
            c = s.coord.expand(zi.shape[0], -1, -1, -1)
        else:
            c = torch.cat([occ, F, s.coord.expand(zi.shape[0], -1, -1, -1)], 1)
        h = s.inp(torch.cat([zi, c], 1))
        for bk in s.blocks:
            h = bk(h, e)
        ui = s.out(h)
        ua = s.act(torch.cat([h.mean((2, 3)), za, e], 1))
        return ui, ua


class Data:
    def __init__(s, seed, arm, dev):
        z = np.load(os.path.join(OUT, f"data_s{seed}.npz"))
        if z["amask"].sum(1).max() >= z["amask"].shape[1] and OUT.endswith("c2_sg_20261203"):
            raise RuntimeError("검출 칸이 가득 참 — 잘렸을 수 있다(A 를 늘릴 것)")
        tc = np.load(os.path.join(OUT, "teacher_cond.npz"))
        if not (tc["tokens"] == z["tokens"]).all():
            raise RuntimeError("교사 조건 행 순서 불일치")
        rows = np.arange(len(z["tokens"]))
        if arm == "S":
            rows = shuffle_rows(z["scene"], rows, seed=0)
            if (z["scene"][rows] == z["scene"]).any():
                raise RuntimeError("섞기에 같은 장면 남음")
        s.np = {k: z[k] for k in ("split", "ev", "scene", "L2", "COL", "base", "reg", "sel_dep")}
        T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a)).to(dev, dt)  # noqa: E731
        s.t = dict(anc=T(z["anc"]), conf=T(z["conf"]), mcls=T(z["mcls"]), mreg=T(z["mreg"], torch.float16), amask=T(z["amask"]),
                   occ=T(z["occ"], torch.uint8), gt=T(z["gt"]), x0e=T(z["X0"].mean(1)),
                   tok=T(tc["tok"][rows], torch.float16), geo=T(tc["geo"][rows]), kind=T(tc["kind"][rows], torch.long),
                   valid=T(tc["valid"][rows], torch.bool))

    def batch(s, idx):
        ix = torch.as_tensor(idx, device=s.t["anc"].device)
        b = {k: v[ix] for k, v in s.t.items()}
        b["tok"] = b["tok"].float(); b["mreg"] = b["mreg"].float()
        b["occ"] = b["occ"].float() / 255.0
        return b


def mf_loss(m, b, gen):
    occ, F, cvec, hp, _ = m.scene(b)
    B = b["anc"].shape[0]; dev = b["anc"].device
    xi = b["occ"][:, 1:] * 2 - 1; xa = b["gt"].reshape(B, 12) / 10.0
    ni = torch.randn(xi.shape, device=dev, generator=gen); na = torch.randn(xa.shape, device=dev, generator=gen)
    t = torch.rand(B, device=dev, generator=gen); r = torch.rand(B, device=dev, generator=gen)
    t, r = torch.maximum(t, r), torch.minimum(t, r)
    r = torch.where(torch.rand(B, device=dev, generator=gen) < HP["p_rt_equal"], t, r)
    zi = (1 - t)[:, None, None, None] * xi + t[:, None, None, None] * ni
    za = (1 - t)[:, None] * xa + t[:, None] * na
    vi, va = ni - xi, na - xa
    fn = lambda zi_, za_, r_, t_: m.u(zi_, za_, r_, t_, occ, F, cvec, hp, b["x0e"])  # noqa: E731
    (ui, ua), (di, da) = torch.func.jvp(fn, (zi, za, r, t), (vi, va, torch.zeros_like(r), torch.ones_like(t)))
    ti = (vi - (t - r)[:, None, None, None] * di).detach(); ta = (va - (t - r)[:, None] * da).detach()
    err = ((ui - ti) ** 2).mean((1, 2, 3)) + HP["w_act"] * ((ua - ta) ** 2).mean(1)
    wgt = 1.0 / (err.detach() + 1e-3) ** HP["adapt_p"]
    loss = (wgt * err).mean()
    aux = torch.zeros((), device=dev)
    if occ is not None:
        aux = Fn.binary_cross_entropy(occ.clamp(1e-4, 1 - 1e-4), b["occ"][:, :1])
    return loss + HP["w_aux"] * aux, float(err.mean()), float(aux)


@torch.no_grad()
def predict(m, D, idx, dev, bs=64):
    """1 스텝 표본 K 개 평균(잡음 난수 0 고정) → occ (n,3,H,W) [0,1], act (n,6,2) m, occ0 (n,H,W)."""
    g = torch.Generator(device=dev); g.manual_seed(0)
    P, A, O0 = [], [], []
    for b0 in range(0, len(idx), bs):
        b = D.batch(idx[b0:b0 + bs]); B = len(idx[b0:b0 + bs])
        occ, F, cvec, hp, _ = m.scene(b)
        pi = torch.zeros(B, 3, SP.H, SP.W, device=dev); pa = torch.zeros(B, 12, device=dev)
        one, zero = torch.ones(B, device=dev), torch.zeros(B, device=dev)
        for _ in range(HP["K_eval"]):
            ni = torch.randn(B, 3, SP.H, SP.W, device=dev, generator=g); na = torch.randn(B, 12, device=dev, generator=g)
            ui, ua = m.u(ni, na, zero, one, occ, F, cvec, hp, b["x0e"])
            pi += (ni - ui); pa += (na - ua)
        P.append(((pi / HP["K_eval"] + 1) / 2).clamp(0, 1).cpu()); A.append((pa / HP["K_eval"] * 10).reshape(B, 6, 2).cpu())
        O0.append((occ[:, 0] if occ is not None else torch.zeros(B, SP.H, SP.W, device=dev)).cpu())
    return torch.cat(P), torch.cat(A), torch.cat(O0)


def ego_probe_risk(occ, reg):
    """occ (n,3,H,W) 1/2/3 s, reg (n,16,6,2) → 후보별 위험 P (n,16) = max_t,probe occ(자차 중심 + 진행축 ±1.5 m)."""
    n = reg.shape[0]
    tr = reg[:, :, [1, 3, 5]]                                                   # (n,16,3,2)
    prev = torch.cat([torch.zeros_like(reg[:, :, :1]), reg], 2)
    d = (prev[:, :, 1:] - prev[:, :, :-1])[:, :, [1, 3, 5]]
    nr = d.norm(dim=-1, keepdim=True)
    hd = torch.where(nr > 0.2, d / nr.clamp_min(1e-6), torch.tensor([0.0, 1.0]))
    pts = torch.stack([tr, tr + 1.5 * hd, tr - 1.5 * hd], 3)                   # (n,16,3,3,2)
    pts = pts.permute(0, 2, 1, 3, 4).reshape(n, 3, 16 * 3, 2)
    v = SP.sample_occ(occ, pts).reshape(n, 3, 16, 3)
    return v.amax((1, 3))


def l2w(a, b):
    return ((a - b).norm(dim=-1) * torch.as_tensor(WT, dtype=a.dtype)).sum(-1)


def plan_metrics(L2, COL, sel):
    ar = np.arange(len(sel))
    l2 = L2[ar, sel].mean(0); col = COL[ar, sel].astype(np.float64).mean(0)
    cum = lambda v: (v[:2].mean() + v[:4].mean() + v[:6].mean()) / 3  # noqa: E731
    return float(cum(l2)), float(cum(col))


def correct(base, risk, dist, w1, w2):
    return (torch.as_tensor(base) + w1 * torch.log((1 - risk).clamp_min(1e-3)) - w2 * dist).argmax(1).numpy()


def fut_err(P, G):
    """P, G (n,3,H,W) → 1 − soft IoU (n,) 평균(지평 3), MSE (n,)."""
    inter = torch.minimum(P, G).sum((2, 3)); uni = torch.maximum(P, G).sum((2, 3))
    iou = torch.where(uni > 0, inter / uni.clamp_min(1e-6), torch.ones_like(uni))
    return (1 - iou).mean(1).numpy(), ((P - G) ** 2).mean((1, 2, 3)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["T", "S", "O", "NG"]); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, default=HP["steps"]); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    od = os.path.join(OUT, ("smoke_" if a.smoke else "") + f"{a.arm}_s{a.seed}"); os.makedirs(od, exist_ok=True)
    if not a.smoke and os.path.exists(os.path.join(od, "held.npz")):
        raise RuntimeError(f"{od} 이미 있음")
    D = Data(a.seed, a.arm, dev)
    sp, ev = D.np["split"], D.np["ev"].astype(bool)
    tr = np.where((sp == 0) & ev)[0]; tu = np.where((sp == 1) & ev)[0]; he = np.where((sp == 2) & ev)[0]
    if a.smoke:
        tu, he = tu[:256], tu[256:512]          # 스모크는 held 를 읽지 않는다(사전 등록 전 결과 금지)
    m = Model(a.arm).to(dev)
    wiring = dict(tok_rows_differ_from_T=float((D.t["tok"].float() != torch.as_tensor(np.load(os.path.join(OUT, "teacher_cond.npz"))["tok"], device=dev).float()).flatten(1).any(1).float().mean()),
                  n_params=sum(p.numel() for p in m.parameters()), teacher_modules=m.use_t)
    print(f"[c2sg {a.arm} s{a.seed}] 배선 {wiring}", flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / HP["warmup"]) * 0.5 * (1 + np.cos(np.pi * min(i, a.steps) / a.steps)))
    rng = np.random.default_rng(a.seed); gen = torch.Generator(device=dev); gen.manual_seed(a.seed)
    t0 = time.time(); log = []
    torch.cuda.reset_peak_memory_stats()
    m.train()
    for it in range(a.steps):
        idx = np.sort(rng.choice(tr, HP["batch"], replace=False))
        loss, e, x = mf_loss(m, D.batch(idx), gen)
        if not torch.isfinite(loss):
            raise RuntimeError(f"비유한 손실 it={it}")                   # 건너뛰지 않는다
        opt.zero_grad(set_to_none=True); loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        if it % 200 == 0 or it == a.steps - 1:
            gate = float(torch.tanh(m.gate)) if m.use_t else 0.0
            gate_c = float(torch.tanh(m.gate_c)) if m.use_t else 0.0
            log.append(dict(it=it, mf=e, aux=x, gn=float(gn), gate=gate, gate_c=gate_c))
            print(f"[c2sg {a.arm} s{a.seed}] it {it} mf {e:.4f} aux {x:.4f} gn {float(gn):.2f} gate {gate:+.3f}/{gate_c:+.3f} {time.time() - t0:.0f}s", flush=True)
    m.eval()
    tt = time.time() - t0
    out = {}
    for name, ix in (("tune", tu), ("held", he)):
        P, Ah, O0 = predict(m, D, ix, dev)
        G = D.batch(ix)["occ"].cpu() if len(ix) <= 512 else torch.cat([D.batch(ix[k:k + 512])["occ"].cpu() for k in range(0, len(ix), 512)])
        reg = torch.as_tensor(D.np["reg"][ix])
        risk = ego_probe_risk(P, reg)
        dist = l2w(reg, Ah[:, None])
        e_iou, e_mse = fut_err(P, G[:, 1:])
        c_iou, _ = fut_err(G[:, :1].expand(-1, 3, -1, -1).contiguous(), G[:, 1:])    # 정지 복사 기준(진단)
        out[name] = dict(ix=ix, risk=risk.numpy(), dist=dist.numpy(), e_iou=e_iou, e_mse=e_mse, c_iou=c_iou,
                         act_l2=l2w(Ah, torch.as_tensor(np.load(os.path.join(OUT, f"data_s{a.seed}.npz"))["gt"][ix])).numpy(),
                         occ0_bce=Fn.binary_cross_entropy(O0.clamp(1e-4, 1 - 1e-4), G[:, 0], reduction="none").mean((1, 2)).numpy())
    # 보정 가중치: fit-tune 에서만 고른다(규칙: 충돌 ≤ 배포 + 0.01 %p 인 것 중 L2 최소 → 작은 w1 → 작은 w2)
    L2, COL, base = D.np["L2"], D.np["COL"], D.np["base"]
    tuj = out["tune"]; ix = tuj["ix"]
    b_l2, b_col = plan_metrics(L2[ix], COL[ix], base[ix].argmax(1))
    rows = []
    for w1 in W1:
        for w2 in W2:
            sel = correct(base[ix], torch.as_tensor(tuj["risk"]), torch.as_tensor(tuj["dist"]), w1, w2)
            l2, col = plan_metrics(L2[ix], COL[ix], sel)
            rows.append(dict(w1=w1, w2=w2, L2=l2, col=col))
    feas = [r for r in rows if r["col"] <= b_col + COL_TOL]
    best = min(feas, key=lambda r: (r["L2"], r["w1"], r["w2"]))
    hj = out["held"]; ixh = hj["ix"]
    sel_h = correct(base[ixh], torch.as_tensor(hj["risk"]), torch.as_tensor(hj["dist"]), best["w1"], best["w2"])
    sel_b = base[ixh].argmax(1)
    ar = np.arange(len(ixh))
    np.savez(os.path.join(od, "held.npz"), ix=ixh, scene=D.np["scene"][ixh], e_iou=hj["e_iou"], e_mse=hj["e_mse"], c_iou=hj["c_iou"],
             act_l2=hj["act_l2"], occ0_bce=hj["occ0_bce"], sel=sel_h, sel_base=sel_b,
             l2w=(L2[ixh][ar, sel_h] * WT).sum(1), colw=(COL[ixh][ar, sel_h].astype(np.float64) * WT).sum(1),
             l2w_base=(L2[ixh][ar, sel_b] * WT).sum(1), colw_base=(COL[ixh][ar, sel_b].astype(np.float64) * WT).sum(1),
             risk=hj["risk"], dist=hj["dist"])
    h_l2, h_col = plan_metrics(L2[ixh], COL[ixh], sel_h); hb_l2, hb_col = plan_metrics(L2[ixh], COL[ixh], sel_b)
    info = dict(arm=a.arm, seed=a.seed, wiring=wiring, steps=a.steps, smoke=a.smoke, hp=HP, n=dict(train=len(tr), tune=len(tu), held=len(ixh)),
                train_s=tt, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30, log=log, tune_base=dict(L2=b_l2, col=b_col),
                tune_table=rows, choice=best, held=dict(e_iou=float(hj["e_iou"].mean()), e_mse=float(hj["e_mse"].mean()),
                copy_iou=float(hj["c_iou"].mean()), act_l2=float(hj["act_l2"].mean()), occ0_bce=float(hj["occ0_bce"].mean()),
                L2=h_l2, col=h_col, base_L2=hb_l2, base_col=hb_col))
    json.dump(info, open(os.path.join(od, "info.json"), "w"), indent=1)
    print(f"[c2sg {a.arm} s{a.seed}] 끝 {tt:.0f}s peak {info['peak_gb']:.1f}GB held e_iou {info['held']['e_iou']:.4f} "
          f"L2 {h_l2:.4f} col {h_col:.5f} (base {hb_l2:.4f}/{hb_col:.5f}) w {best['w1']},{best['w2']}", flush=True)


if __name__ == "__main__":
    main()
