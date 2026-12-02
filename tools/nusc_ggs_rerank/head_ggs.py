# 신규(2026-12-02): GGS-R — 통과한 교사 재선택 머리(G, docs/teacher_linked_splat_meanflow_20261201.md §7.4) 위에 교사 Gaussian 장 렌더 가지를 더한다.
#   설계·사전 등록 docs/ggs_r_nusc_20261202.md. 기존 head.py 는 import 만 한다(무수정).
"""명령
  select <seed> <arm> : train 장면 2 겹 교차 적합으로 (lr, ep, μ) 선택(재선택 머리와 같은 격자·규칙) → choice_s{s}_{arm}.json (val 을 읽지 않음)
  final  <seed> <arm> : 고른 값으로 train 전체 학습 → val 예측만 저장(지표 없음) → final_s{s}_{arm}.npz
  judge               : 12 개 final + 재선택 G final 3 개로 1 회 판정 → judge.json (이미 있으면 거부, 사전 등록 해시 검사)
군: A = G + 교사 GGS(실제) / H = G + 섞은 교사 GGS(장면 단위 Sattolo, 기하·칸 토큰 모두 공여 장면) / Z = G + GGS 가지(장 비움, 렌더 0)
    / U = G + 학생 검출 Gaussian(진단). 기준 G = 재선택 머리 final_s{s}_G.npz(통과본 그대로).
모든 군에서 재선택 머리의 교사 토큰 cross-attn 은 실제 교사(G 와 같음)."""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "teacher_splat_mf"))
import tools.nusc_teacher_rerank.head as RH  # noqa: E402
from tools.nusc_ggs_rerank import ggs_field as GF  # noqa: E402
from probe_hidden_nusc import fold_of  # noqa: E402

RW = os.path.join(ROOT, "results/nusc_teacher_rerank_20261201")
OUT = os.environ.get("GGSR_W", os.path.join(ROOT, "results/ggs_r_nusc_20261202"))
FIELD = os.path.join(ROOT, "results/ggs_r_nusc_20261202/field")
SMOKE = os.environ.get("GGSR_SMOKE") == "1"
ARMS = ("A", "H", "Z", "U")
C_FEAT = 32
PROBE_D = 64
LRS, EPS, MUS = RH.LRS, RH.EPS, RH.MUS
if SMOKE:
    LRS, EPS = [1e-3], [1]
PREREG_FILES = ["docs/ggs_r_nusc_20261202.md", "tools/nusc_ggs_rerank/ggs_field.py", "tools/nusc_ggs_rerank/head_ggs.py",
                "tools/nusc_ggs_rerank/prep_field.py"]


def load_prep(seed, split):
    z = np.load(os.path.join(RW, f"prep_s{seed}_{split}.npz"))
    return {k: z[k] for k in z.files}


def build(seg, use_tok=True):
    import torch
    import torch.nn as nn
    torch.manual_seed(0)                                    # 재선택 머리와 같은 초기화 시드 → base 초기값이 G 와 같다
    base = RH.build_model("G", 33, seg)

    class GGSHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.seg = [int(x) for x in seg]
            self.g_geom = nn.Sequential(nn.Linear(GF.G_DIM, C_FEAT), nn.SiLU(), nn.Linear(C_FEAT, C_FEAT))
            self.g_kind = nn.Embedding(GF.N_KIND, C_FEAT)
            self.use_tok = use_tok
            self.g_tok = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, C_FEAT))
            self.g_fn = nn.LayerNorm(C_FEAT)
            self.g_probe = nn.Sequential(nn.LayerNorm(GF.P * (C_FEAT + 1)), nn.Linear(GF.P * (C_FEAT + 1), PROBE_D), nn.SiLU())
            self.g_norm = nn.LayerNorm(GF.NT * PROBE_D)
            self.g_proj = nn.Linear(GF.NT * PROBE_D, 256)
            self.g_gate = nn.Parameter(torch.zeros(256))     # 채널 게이트 0 초기화 → 시작 시 G 와 같은 함수

        def ggs(self, traj, fld, stok):
            f = self.g_geom(fld["geom"]) + self.g_kind(fld["kind"])
            if self.use_tok:
                has = (fld["slot"] >= 0)
                f = f + self.g_tok(stok) * has[..., None].to(f.dtype)
            f = self.g_fn(f)                                                       # (B,K,C)
            wt, A = GF.render_weights(traj, fld)                                   # (B,M,T,P,K), (B,M,T,P)
            Fr = torch.einsum("bmtpk,bkc->bmtpc", wt, f)
            x = torch.cat([Fr, A[..., None]], -1)
            B, M, T = traj.shape[:3]
            x = self.g_probe(x.reshape(B, M, T, -1)).reshape(B, M, -1)
            return self.g_gate * self.g_proj(self.g_norm(x))

        def forward(self, x0, q, t, traj, fld, stok):
            b = self.base
            h = b.inp(torch.cat([x0, b.qn(q)], -1))
            h = b.sa(h)
            kv = b.tp(b.tn(t)) + b.temb[b.tid]
            a, _ = b.xa(b.xn(h), kv, kv, need_weights=False)
            h = h + torch.tanh(b.gate) * a
            h = h + self.ggs(traj, fld, stok)
            h = h + b.ff(b.fn(h))
            h = b.on(h)
            return b.o_l2(h)[..., 0], b.o_col(h)[..., 0]
    return GGSHead()


def slot_tokens(T, rows, seg):
    """T (n,601,256) fp16 GPU, rows (B,) → (B, 9, 256): detection 칸 8 개(각 21 토큰 평균) + map 68 토큰 평균. PCA 는 선형이라 평균 순서 무관."""
    import torch
    det = T[rows, seg[1]:seg[2]].float()
    if det.shape[1] != 168:
        raise RuntimeError(f"detection 토큰 {det.shape[1]} ≠ 168")
    det = det.reshape(len(rows), 8, 21, -1).mean(2)
    mp = T[rows, seg[4]:seg[5]].float()
    if mp.shape[1] != 68:
        raise RuntimeError(f"map 토큰 {mp.shape[1]} ≠ 68")
    return torch.cat([det, mp.mean(1, keepdim=True)], 1)


class Data:
    def __init__(self, z, arm, T, seed, split, stats=None):
        import torch
        dev = "cuda"
        self.base = RH.Data(z, "G", T, stats=stats)              # x0 표준화·q·교사 행(실제)·라벨 — 재선택 머리와 같음
        self.stats = self.base.stats
        self.traj = torch.as_tensor(z["reg"].astype(np.float32), device=dev)
        n = len(z["tokens"])
        if arm == "U":
            f = GF.load_field(os.path.join(FIELD, f"student_s{seed}_{split}.npz"))
        else:
            f = GF.load_field(os.path.join(FIELD, f"teacher_{split}.npz"))
        if not (f["tokens"] == z["tokens"]).all():
            raise RuntimeError("Gaussian 장 표본 순서 불일치")
        rows = np.arange(n)
        if arm == "H":
            rows = np.load(os.path.join(FIELD, f"donor_{split}.npy"))
            if (z["scene"][rows] == z["scene"]).any():
                raise RuntimeError("섞기 공여가 같은 장면")
        self.fld = GF.field_to_torch(f, rows, dev)
        if arm == "Z":
            self.fld["valid"] = torch.zeros_like(self.fld["valid"])
        self.trow_g = torch.as_tensor(z["trow"][rows], device=dev)   # GGS 칸 토큰 = Gaussian 과 같은 표본(섞기면 공여)
        self.T = T
        self.seg = np.load(os.path.join(RW, "teacher", "meta.npz"))["seg"].tolist()

    def batch(self, ix):
        import torch
        x0, q, t, y, c = self.base.batch(ix)
        ixt = torch.as_tensor(ix, device="cuda")
        fld = {k: v[ixt] for k, v in self.fld.items()}
        stok = slot_tokens(self.T, self.trow_g[ixt], self.seg)
        st = torch.gather(stok, 1, fld["slot"].clamp(0, 8)[..., None].expand(-1, -1, stok.shape[-1]))
        return (x0, q, t, self.traj[ixt], fld, st), y, c


def train_eval(arm, dtr, tr_idx, dte_list, lr, eps, seed=0):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    seg = np.load(os.path.join(RW, "teacher", "meta.npz"))["seg"]
    m = build(seg, use_tok=(arm != "U")).cuda()
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    steps_ep = int(np.ceil(len(tr_idx) / RH.BATCH)); warm = 200; step = 0; out = {}
    for ep in range(1, max(eps) + 1):
        m.train(); perm = rng.permutation(tr_idx); tot = 0.0
        for b in range(steps_ep):
            ix = perm[b * RH.BATCH:(b + 1) * RH.BATCH]
            inp, y, c = dtr.batch(ix)
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / warm)
            l2h, cl = m(*inp)
            loss = F.mse_loss(l2h, y) + F.binary_cross_entropy_with_logits(cl, c)
            if not torch.isfinite(loss):
                raise RuntimeError(f"비유한 손실 ep {ep} step {step}")   # 건너뛰지 않음
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1; tot += float(loss)
        if ep in eps:
            m.eval(); res = []
            with torch.no_grad():
                for d, idx in dte_list:
                    L, Pp = [], []
                    for b in range(0, len(idx), 512):
                        inp, _, _ = d.batch(idx[b:b + 512])
                        a1, a2 = m(*inp); L.append(a1.cpu().numpy()); Pp.append(torch.sigmoid(a2).cpu().numpy())
                    res.append((np.concatenate(L), np.concatenate(Pp)))
            out[ep] = res
            gn = float(m.g_gate.abs().mean()); gt = float(torch.tanh(m.base.gate))
            print(f"  [{arm} lr {lr:g}] ep {ep} 평균 손실 {tot / steps_ep:.4f} GGS 게이트 |g| 평균 {gn:.4f} 교사 xattn tanh(g) {gt:.4f}", flush=True)
    return out, m


def cmd_select(seed, arm):
    z = load_prep(seed, "train"); T = RH.load_T()
    ev = np.where(z["ev"])[0]
    if SMOKE:
        ev = ev[:3000]
    fold = np.array([fold_of(c) for c in z["scene"]])
    L2e, COLe = z["L2"][ev], z["COL"][ev]
    base = RH.metrics(L2e, COLe, z["sel_dep"][ev])
    oof = {(lr, ep): (np.zeros((len(ev), 16)), np.zeros((len(ev), 16))) for lr in LRS for ep in EPS}
    pos = {int(i): k for k, i in enumerate(ev)}
    t0 = time.time()
    x0 = z["X0"].astype(np.float32)
    for k in range(2):
        tr = ev[fold[ev] != k]; te = ev[fold[ev] == k]
        st = (x0[tr].reshape(-1, x0.shape[-1]).mean(0), x0[tr].reshape(-1, x0.shape[-1]).std(0) + 1e-6)
        dk = Data(z, arm, T, seed, "train", stats=st)
        for lr in LRS:
            out, _ = train_eval(arm, dk, tr, [(dk, te)], lr, EPS)
            ti = np.array([pos[int(i)] for i in te])
            for ep in EPS:
                oof[(lr, ep)][0][ti] = out[ep][0][0]; oof[(lr, ep)][1][ti] = out[ep][0][1]
    best, rows, feas = RH.pick(oof, L2e, COLe, base[1])
    res = dict(seed=seed, arm=arm, n_train_eval=int(len(ev)), base_train=dict(L2=base[0], col=base[1]), choice=best, feasible=feas,
               rule="재선택 머리 §7.4 와 같음: OOF col ≤ 배포 col + 0.01%p 중 OOF L2 최소(같으면 작은 μ→lr→ep), 없으면 col 최소",
               grid=rows, sec=time.time() - t0, smoke=SMOKE)
    json.dump(res, open(os.path.join(OUT, f"choice_s{seed}_{arm}.json"), "w"), indent=1)
    print(f"[select s{seed} {arm}] 배포 train L2 {base[0]:.4f} col {100 * base[1]:.4f}% → 선택 {best} (가능 {feas}) {time.time() - t0:.0f}s", flush=True)


def cmd_final(seed, arm):
    import torch
    if SMOKE:
        raise SystemExit("스모크는 final(val) 금지")
    ch = json.load(open(os.path.join(OUT, f"choice_s{seed}_{arm}.json")))["choice"]
    out_p = os.path.join(OUT, f"final_s{seed}_{arm}.npz")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 이미 있음")
    zt = load_prep(seed, "train"); zv = load_prep(seed, "val"); T = RH.load_T()
    dt = Data(zt, arm, T, seed, "train"); dv = Data(zv, arm, T, seed, "val", stats=dt.stats)
    ev_t = np.where(zt["ev"])[0]; idx_v = np.arange(len(zv["tokens"]))
    out, m = train_eval(arm, dt, ev_t, [(dv, idx_v)], ch["lr"], [ch["ep"]])
    lh, pc = out[ch["ep"]][0]
    hp = os.path.join(OUT, f"head_s{seed}_{arm}.pth"); torch.save(m.state_dict(), hp)
    h = hashlib.md5(open(hp, "rb").read()).hexdigest()
    np.savez(out_p, l2hat=lh, pcol=pc, mu=ch["mu"], lr=ch["lr"], ep=ch["ep"], head_md5=h, ggs_gate=float(m.g_gate.abs().mean()),
             xattn_gate=float(torch.tanh(m.base.gate)), tokens=zv["tokens"])
    print(f"[final s{seed} {arm}] 저장 {out_p} (머리 md5 {h}) — 지표는 judge 에서 1 회", flush=True)


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


def cmd_judge():
    jp = os.path.join(OUT, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 이 이미 있다 — val 판정은 1 회")
    pr = json.load(open(os.path.join(OUT, "prereg.json")))
    for p in PREREG_FILES[1:]:
        if sha(p) != pr["sha256"][p]:
            raise SystemExit(f"사전 등록 뒤 코드가 바뀌었다: {p}")
    for s in range(3):
        for arm in ARMS:
            if not os.path.exists(os.path.join(OUT, f"final_s{s}_{arm}.npz")):
                raise SystemExit(f"final_s{s}_{arm} 없음")
    R = dict(seeds={}); per = {}; perc = {}
    z0 = load_prep(0, "val"); ev0 = z0["ev"]
    for s in range(3):
        zv = load_prep(s, "val"); ev = zv["ev"]; L2, COL = zv["L2"][ev], zv["COL"][ev]
        if not ((ev == ev0).all() and (zv["tokens"] == z0["tokens"]).all()):
            raise RuntimeError("시드마다 val 표본이 다르다")
        ar = np.arange(int(ev.sum())); r = {}
        sels = dict(B=zv["sel_dep"][ev])
        for arm in ("G",) + ARMS:
            f = np.load(os.path.join(RW if arm == "G" else OUT, f"final_s{s}_{arm}.npz"))
            assert (f["tokens"] == zv["tokens"]).all()
            sels[arm] = (f["l2hat"] + float(f["mu"]) * f["pcol"]).argmin(1)[ev]
        for arm, sel in sels.items():
            l2, col = RH.metrics(L2, COL, sel)
            r[arm] = dict(L2=l2, col=col, changed_vs_G=float((sel != sels["G"]).mean()))
            per.setdefault(arm, []).append((L2[ar, sel] * RH.WT).sum(1))
            perc.setdefault(arm, []).append((COL[ar, sel].astype(np.float64) * RH.WT).sum(1))
        R["seeds"][f"s{s}"] = r
        print(f"[s{s}] " + json.dumps(r), flush=True)
    scene = z0["scene"][ev0]
    g = lambda a, m: np.array([R["seeds"][f"s{s}"][a][m] for s in range(3)])  # noqa: E731
    d = {k: g("A", "L2") - g(k, "L2") for k in ("G", "H", "Z", "U")}
    dcol = g("A", "col") - g("G", "col")
    sc = np.unique(scene); rows = {c: np.where(scene == c)[0] for c in sc}
    cnt = np.array([len(rows[c]) for c in sc])
    rng = np.random.default_rng(0); K = [rng.integers(0, len(sc), len(sc)) for _ in range(10000)]

    def boot(dv):
        sums = np.array([dv[rows[c]].sum() for c in sc])
        bs = np.array([sums[k].sum() / cnt[k].sum() for k in K])
        return dict(mean=float(dv.mean()), p99_17=float(np.percentile(bs, 100 - 0.8333)), p0_83=float(np.percentile(bs, 0.8333)),
                    p97_5=float(np.percentile(bs, 97.5)))
    Pb = {k: boot(np.mean([per["A"][s] - per[k][s] for s in range(3)], 0)) for k in ("G", "H", "Z", "U")}
    Pc = boot(np.mean([perc["A"][s] - perc["G"][s] for s in range(3)], 0))
    c1 = bool(d["G"].mean() <= -0.010 and (d["G"] < 0).all() and Pb["G"]["p99_17"] < 0)
    c2 = bool(Pb["H"]["p99_17"] < 0 and Pb["Z"]["p99_17"] < 0)
    c3 = bool(Pc["p97_5"] <= 0.0002)
    verdict = "PASS" if (c1 and c2 and c3) else ("L2 개선, 충돌 미달" if (c1 and c2) else "FAIL")
    R.update(dL2_A_minus={k: v.tolist() for k, v in d.items()}, dcol_A_G_pctpt=(100 * dcol).tolist(), boot_L2=Pb, boot_col_A_G=Pc,
             c1_effect_vs_G=c1, c2_teacher_attrib=c2, c3_col_noninf=c3, verdict=verdict,
             rule="docs/ggs_r_nusc_20261202.md §4: c1 평균 ΔL2(A−G) ≤ −0.010·세 시드 < 0·부트스트랩 99.17 < 0; c2 ΔL2(A−H),(A−Z) 부트스트랩 99.17 < 0; "
                  "c3 Δcol(A−G) 부트스트랩 97.5 ≤ +0.02%p. U 는 진단.", time=time.strftime("%F %T"))
    json.dump(R, open(jp, "w"), indent=1)
    print(f"ΔL2 A−G {d['G'].round(4)} A−H {d['H'].round(4)} A−Z {d['Z'].round(4)} A−U {d['U'].round(4)} | Δcol A−G {(100 * dcol).round(4)}%p | "
          f"boot {json.dumps(Pb)} col {json.dumps(Pc)} → c1 {c1} c2 {c2} c3 {c3} → {verdict}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("seed", nargs="?", type=int); ap.add_argument("arm", nargs="?")
    a = ap.parse_args()
    allow = os.environ.get("GGSR_ALLOW_GPU")
    if a.cmd != "judge" and (allow is None or os.environ.get("CUDA_VISIBLE_DEVICES") != allow):
        raise SystemExit("GGSR_ALLOW_GPU 와 CUDA_VISIBLE_DEVICES 를 같게 지정")
    if a.arm is not None and a.arm not in ARMS:
        raise SystemExit(f"arm 은 {ARMS}")
    os.makedirs(OUT, exist_ok=True)
    {"select": lambda: cmd_select(a.seed, a.arm), "final": lambda: cmd_final(a.seed, a.arm), "judge": cmd_judge}[a.cmd]()


if __name__ == "__main__":
    main()
