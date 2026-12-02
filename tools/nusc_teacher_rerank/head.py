# 신규(2026-12-01): 교사 토큰 계획 모드 재선택 머리 — 학습·하이퍼파라미터 선택(train 교차 적합)·최종 학습·val 1 회 판정. 사전 등록 문서 §7.4.
"""명령
  select <seed> <arm>   : train 장면 2 겹 교차 적합으로 (lr, epoch, μ) 선택 → choice_s{s}_{arm}.json   (val 을 읽지 않음)
  final  <seed> <arm>   : 고른 값으로 train 전체 학습 → 머리 저장·val 예측 저장(지표 계산 안 함) → final_s{s}_{arm}.npz
  judge                 : 9 개 final 이 모두 있을 때 1 회만 — 사전 등록 규칙으로 판정 → judge.json (이미 있으면 거부)
군(arm): G(실제 교사) / S(G-shuf, 장면 단위 고정점 없는 순열) / O(G-off, 교사 cross-attn 없음).
GPU: CUDA_VISIBLE_DEVICES=2 만(이번 승인). 교사 토큰 memmap 을 GPU 에 한 번 올린다(10.5 GB fp16).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "teacher_splat_mf"))
from probe_hidden_nusc import fold_of, shuffle_rows  # noqa: E402

W = os.environ.get("RERANK_W", os.path.join(ROOT, "results/nusc_teacher_rerank_20261201"))   # RERANK_W = 시험 전용
LRS = [3e-4, 1e-3]
EPS = [6, 12]
MUS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
COL_TOL = 0.0001          # train 선택 규칙: OOF 충돌 avg ≤ 배포 + 0.01 %p (비율 단위)
BATCH = 256
# 평가기 L2 avg = (cum1s + cum2s + cum3s)/3, cum_j = 시점 0..j 평균 → 시점 가중치
WT = np.array([(1 / 3) * ((t <= 1) / 2 + (t <= 3) / 4 + (t <= 5) / 6) for t in range(6)])


def metrics(L2, COL, sel):
    ar = np.arange(len(sel))
    l2 = L2[ar, sel].mean(0); col = COL[ar, sel].astype(np.float64).mean(0)
    cum = lambda v: (v[:2].mean() + v[:4].mean() + v[:6].mean()) / 3
    return float(cum(l2)), float(cum(col))


def load(seed, split):
    z = np.load(os.path.join(W, f"prep_s{seed}_{split}.npz"))
    return {k: z[k] for k in z.files}


def teacher_rows(z, arm):
    if arm == "S":
        return shuffle_rows(z["scene"], z["trow"], seed=0)
    return z["trow"]


def build_model(arm, d0, seg):
    import torch
    import torch.nn as nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.qn = nn.LayerNorm(256)
            self.inp = nn.Sequential(nn.Linear(d0 + 256, 256), nn.GELU(), nn.Linear(256, 256))
            self.sa = nn.TransformerEncoderLayer(256, 8, 1024, dropout=0.1, batch_first=True, norm_first=True)
            self.use_t = arm != "O"
            if self.use_t:
                self.tn = nn.LayerNorm(256); self.tp = nn.Linear(256, 256)
                self.temb = nn.Parameter(torch.zeros(len(seg) - 1, 256))
                tid = torch.zeros(int(seg[-1]), dtype=torch.long)
                for k in range(len(seg) - 1):
                    tid[seg[k]:seg[k + 1]] = k
                self.register_buffer("tid", tid)
                self.xn = nn.LayerNorm(256); self.xa = nn.MultiheadAttention(256, 8, dropout=0.1, batch_first=True)
                self.gate = nn.Parameter(torch.zeros(1))        # 0 초기화 → 시작 시 G-off 와 같은 함수
            self.fn = nn.LayerNorm(256); self.ff = nn.Sequential(nn.Linear(256, 1024), nn.GELU(), nn.Dropout(0.1), nn.Linear(1024, 256))
            self.on = nn.LayerNorm(256); self.o_l2 = nn.Linear(256, 1); self.o_col = nn.Linear(256, 1)

        def forward(self, x0, q, t=None):
            h = self.inp(torch.cat([x0, self.qn(q)], -1))
            h = self.sa(h)
            if self.use_t:
                kv = self.tp(self.tn(t)) + self.temb[self.tid]
                a, _ = self.xa(self.xn(h), kv, kv, need_weights=False)
                h = h + torch.tanh(self.gate) * a
            h = h + self.ff(self.fn(h))
            h = self.on(h)
            return self.o_l2(h)[..., 0], self.o_col(h)[..., 0]
    return Head()


class Data:
    def __init__(self, z, arm, T, stats=None):
        import torch
        dev = "cuda"
        ev = z["ev"]
        self.L2 = z["L2"]; self.COL = z["COL"]; self.ev = ev
        x0 = z["X0"].astype(np.float32)
        if stats is None:
            stats = (x0[ev].reshape(-1, x0.shape[-1]).mean(0), x0[ev].reshape(-1, x0.shape[-1]).std(0) + 1e-6)
        self.stats = stats
        self.x0 = torch.as_tensor((x0 - stats[0]) / stats[1], device=dev)
        self.q = torch.as_tensor(z["feat16"].astype(np.float32), device=dev)
        self.tr = torch.as_tensor(teacher_rows(z, arm), device=dev)
        self.T = T
        l2 = np.nan_to_num(z["L2"].mean(-1)); y = l2 - l2.mean(1, keepdims=True)
        self.y = torch.as_tensor(y.astype(np.float32), device=dev)
        self.c = torch.as_tensor((z["COL"].max(-1) > 0).astype(np.float32), device=dev)

    def batch(self, ix):
        import torch
        ix = torch.as_tensor(ix, device="cuda")
        t = self.T[self.tr[ix]].float() if self.T is not None else None
        return self.x0[ix], self.q[ix], t, self.y[ix], self.c[ix]


def train_eval(arm, dtr, tr_idx, dte_list, lr, eps, seed=0):
    """tr_idx 로 학습, eps 의 각 epoch 끝에서 dte_list[(data, idx)] 예측 반환: {ep: [(l2hat, pcol), ...]}"""
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    seg = np.load(os.path.join(W, "teacher", "meta.npz"))["seg"]
    m = build_model(arm, dtr.x0.shape[-1], seg).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    steps_ep = int(np.ceil(len(tr_idx) / BATCH)); warm = 200; step = 0; out = {}
    for ep in range(1, max(eps) + 1):
        m.train(); perm = rng.permutation(tr_idx); tot = 0.0
        for b in range(steps_ep):
            ix = perm[b * BATCH:(b + 1) * BATCH]
            x0, q, t, y, c = dtr.batch(ix)
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / warm)
            l2h, cl = m(x0, q, t)
            loss = F.mse_loss(l2h, y) + F.binary_cross_entropy_with_logits(cl, c)
            if not torch.isfinite(loss):
                raise RuntimeError(f"비유한 손실 ep {ep} step {step}")   # 건너뛰지 않음
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1; tot += float(loss)
        if ep in eps:
            m.eval(); res = []
            with torch.no_grad():
                for d, idx in dte_list:
                    L, P = [], []
                    for b in range(0, len(idx), 1024):
                        x0, q, t, _, _ = d.batch(idx[b:b + 1024])
                        a1, a2 = m(x0, q, t); L.append(a1.cpu().numpy()); P.append(torch.sigmoid(a2).cpu().numpy())
                    res.append((np.concatenate(L), np.concatenate(P)))
            out[ep] = res
            g = float(torch.tanh(m.gate)) if m.use_t else None
            print(f"  [{arm} lr {lr:g}] ep {ep} 평균 손실 {tot / steps_ep:.4f} 게이트 tanh(g) {g}", flush=True)
    return out, m


def load_T():
    import torch
    meta = np.load(os.path.join(W, "teacher", "meta.npz"))
    if not os.path.exists(os.path.join(W, "teacher", "DONE")):
        raise SystemExit("교사 토큰 미완성")
    n = len(meta["tokens"])
    mm = np.memmap(os.path.join(W, "teacher", "tok_pca256.f16"), np.float16, "r", shape=(n, 601, 256))
    T = torch.empty((n, 601, 256), dtype=torch.float16, device="cuda")
    for b in range(0, n, 2000):
        T[b:b + 2000] = torch.from_numpy(np.ascontiguousarray(mm[b:b + 2000])).cuda()
    return T


def pick(sel_fn_scores, L2, COL, base_col):
    """sel_fn_scores: {(lr, ep): (l2hat, pcol)} (OOF) → 사전 등록 규칙으로 (lr, ep, μ)"""
    rows = []
    for (lr, ep), (lh, pc) in sel_fn_scores.items():
        for mu in MUS:
            sel = (lh + mu * pc).argmin(1)
            l2, col = metrics(L2, COL, sel)
            rows.append(dict(lr=lr, ep=ep, mu=mu, L2=l2, col=col))
    feas = [r for r in rows if r["col"] <= base_col + COL_TOL]
    key = lambda r: (r["L2"], r["mu"], r["lr"], r["ep"])
    best = min(feas, key=key) if feas else min(rows, key=lambda r: (r["col"], r["L2"], r["mu"], r["lr"], r["ep"]))
    return best, rows, bool(feas)


def cmd_select(seed, arm):
    z = load(seed, "train"); T = load_T() if arm != "O" else None
    ev = np.where(z["ev"])[0]
    fold = np.array([fold_of(c) for c in z["scene"]])
    L2e, COLe = z["L2"][ev], z["COL"][ev]
    base = metrics(L2e, COLe, z["sel_dep"][ev])
    oof = {(lr, ep): (np.zeros((len(ev), 16)), np.zeros((len(ev), 16))) for lr in LRS for ep in EPS}
    pos = {int(i): k for k, i in enumerate(ev)}
    t0 = time.time()
    for k in range(2):
        tr = ev[fold[ev] != k]; te = ev[fold[ev] == k]
        # 교차 적합에서는 학습 겹 통계로 X0 표준화(누설 없음)
        x0 = z["X0"].astype(np.float32)
        st = (x0[tr].reshape(-1, x0.shape[-1]).mean(0), x0[tr].reshape(-1, x0.shape[-1]).std(0) + 1e-6)
        dk = Data(z, arm, T, stats=st)
        for lr in LRS:
            out, _ = train_eval(arm, dk, tr, [(dk, te)], lr, EPS)
            ti = np.array([pos[int(i)] for i in te])
            for ep in EPS:
                oof[(lr, ep)][0][ti] = out[ep][0][0]; oof[(lr, ep)][1][ti] = out[ep][0][1]
    best, rows, feas = pick(oof, L2e, COLe, base[1])
    res = dict(seed=seed, arm=arm, n_train_eval=int(len(ev)), base_train=dict(L2=base[0], col=base[1]), choice=best, feasible=feas,
               rule="OOF col ≤ 배포 col + 0.01%p 중 OOF L2 최소(같으면 작은 μ→lr→ep), 없으면 col 최소", grid=rows, sec=time.time() - t0)
    json.dump(res, open(os.path.join(W, f"choice_s{seed}_{arm}.json"), "w"), indent=1)
    print(f"[select s{seed} {arm}] 배포 train L2 {base[0]:.4f} col {100 * base[1]:.4f}% → 선택 {best} (가능 {feas}) {time.time() - t0:.0f}s", flush=True)


def cmd_final(seed, arm):
    import torch
    ch = json.load(open(os.path.join(W, f"choice_s{seed}_{arm}.json")))["choice"]
    out_p = os.path.join(W, f"final_s{seed}_{arm}.npz")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 이미 있음 — 다시 만들지 않음")
    zt = load(seed, "train"); zv = load(seed, "val")
    T = load_T() if arm != "O" else None
    dt = Data(zt, arm, T); dv = Data(zv, arm, T, stats=dt.stats)
    ev_t = np.where(zt["ev"])[0]; idx_v = np.arange(len(zv["tokens"]))
    out, m = train_eval(arm, dt, ev_t, [(dv, idx_v)], ch["lr"], [ch["ep"]])
    lh, pc = out[ch["ep"]][0]
    torch.save(m.state_dict(), os.path.join(W, f"head_s{seed}_{arm}.pth"))
    h = hashlib.md5(open(os.path.join(W, f"head_s{seed}_{arm}.pth"), "rb").read()).hexdigest()
    g = float(torch.tanh(m.gate)) if m.use_t else None
    np.savez(out_p, l2hat=lh, pcol=pc, mu=ch["mu"], lr=ch["lr"], ep=ch["ep"], head_md5=h, gate=np.nan if g is None else g,
             tokens=zv["tokens"])
    print(f"[final s{seed} {arm}] 저장 {out_p} (머리 md5 {h}, tanh(g) {g}) — 지표는 judge 에서 1 회", flush=True)


def cmd_judge():
    jp = os.path.join(W, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 이 이미 있다 — val 판정은 1 회")
    for s in range(3):
        for arm in "GSO":
            if not os.path.exists(os.path.join(W, f"final_s{s}_{arm}.npz")):
                raise SystemExit(f"final_s{s}_{arm} 없음")
    R = dict(seeds={}); per = {}
    ev0 = load(0, "val")["ev"]
    for s in range(3):
        zv = load(s, "val"); ev = zv["ev"]; L2, COL = zv["L2"][ev], zv["COL"][ev]
        if not (ev == ev0).all() or not (zv["tokens"] == load(0, "val")["tokens"]).all():
            raise RuntimeError("시드마다 val 평가 표본이 다르다(미래 GT 완비 여부는 시드와 무관해야 함)")
        dep = zv["sel_dep"][ev]
        r = dict(B=dict(zip(("L2", "col"), metrics(L2, COL, dep))))
        ar = np.arange(int(ev.sum())); per.setdefault("B", []).append((L2[ar, dep] * WT).sum(1))
        orc = L2.mean(-1).argmin(1); r["oracle16"] = dict(zip(("L2", "col"), metrics(L2, COL, orc)))
        r["cls_top1"] = dict(zip(("L2", "col"), metrics(L2, COL, zv["cls"][ev].argmax(1))))
        for arm in "GSO":
            f = np.load(os.path.join(W, f"final_s{s}_{arm}.npz"))
            assert (f["tokens"] == zv["tokens"]).all()
            sel = (f["l2hat"] + float(f["mu"]) * f["pcol"]).argmin(1)[ev]
            l2, col = metrics(L2, COL, sel)
            r[arm] = dict(L2=l2, col=col, mu=float(f["mu"]), lr=float(f["lr"]), ep=int(f["ep"]), gate=float(f["gate"]),
                          changed=float((sel != dep).mean()))
            per.setdefault(arm, []).append((L2[ar, sel] * WT).sum(1))
        R["seeds"][f"s{s}"] = r
        print(f"[s{s}] " + json.dumps(r), flush=True)
    scene = load(0, "val")["scene"][load(0, "val")["ev"]]
    g = lambda a, m: np.array([R["seeds"][f"s{s}"][a][m] for s in range(3)])
    dB, dBc = g("G", "L2") - g("B", "L2"), g("G", "col") - g("B", "col")
    dS, dO = g("G", "L2") - g("S", "L2"), g("G", "L2") - g("O", "L2")
    # 장면 부트스트랩(3 시드 평균 ΔL2, 표본 단위 기여 = 시점 가중 L2)
    sc = np.unique(scene); rows = {c: np.where(scene == c)[0] for c in sc}
    rng = np.random.default_rng(0); P = {}
    for name, (a1, a0) in dict(B=("G", "B"), S=("G", "S"), O=("G", "O")).items():
        dv = np.mean([per[a1][s] - per[a0][s] for s in range(3)], 0)
        sums = np.array([dv[rows[c]].sum() for c in sc]); cnt = np.array([len(rows[c]) for c in sc])
        bs = []
        for _ in range(10000):
            k = rng.integers(0, len(sc), len(sc)); bs.append(sums[k].sum() / cnt[k].sum())
        P[name] = dict(mean=float(dv.mean()), p99_17=float(np.percentile(bs, 100 - 0.8333)), p0_83=float(np.percentile(bs, 0.8333)))
    c1 = bool((dB <= -0.010).all() and (dBc <= 0.0002).all())
    c2 = bool(dS.mean() <= -0.005 and (dS < 0).all() and dO.mean() <= -0.005 and (dO < 0).all())
    c3 = bool(all(P[k]["p99_17"] < 0 for k in P))
    R.update(dL2_G_B=dB.tolist(), dcol_G_B_pctpt=(100 * dBc).tolist(), dL2_G_S=dS.tolist(), dL2_G_O=dO.tolist(), boot=P,
             c1_effect=c1, c2_attrib=c2, c3_noise=c3, PASS=bool(c1 and c2 and c3),
             rule="문서 §7.4: 1 세 시드 ΔL2(G−B) ≤ −0.010 & Δcol ≤ +0.02%p; 2 평균 ΔL2(G−S),(G−O) ≤ −0.005 & 세 시드 < 0; 3 장면 부트스트랩 99.17 백분위 < 0(세 대비)",
             time=time.strftime("%F %T"))
    json.dump(R, open(jp, "w"), indent=1)
    print(f"ΔL2 G−B {dB.round(4)} Δcol {(100 * dBc).round(4)}%p | G−S {dS.round(4)} | G−O {dO.round(4)} | boot {json.dumps(P)} "
          f"→ 효과 {c1} 귀속 {c2} 잡음 {c3} → {'PASS' if R['PASS'] else 'FAIL'}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("seed", nargs="?", type=int); ap.add_argument("arm", nargs="?")
    a = ap.parse_args()
    # 수정(2026-12-02): 매시 점검(쉬는 GPU 없게, 사용자 12-01) — 허용 GPU 를 RERANK_ALLOW_GPU 로 지정 가능(기본 2, 종전과 같음).
    allow = os.environ.get("RERANK_ALLOW_GPU", "2")
    if a.cmd != "judge" and os.environ.get("CUDA_VISIBLE_DEVICES") != allow:
        raise SystemExit(f"GPU{allow} 만(CUDA_VISIBLE_DEVICES={allow}; RERANK_ALLOW_GPU 로 변경)")
    if a.arm is not None and a.arm not in ("G", "S", "O"):
        raise SystemExit("arm 은 G/S/O")
    {"select": lambda: cmd_select(a.seed, a.arm), "final": lambda: cmd_final(a.seed, a.arm), "judge": cmd_judge}[a.cmd]()


if __name__ == "__main__":
    main()
