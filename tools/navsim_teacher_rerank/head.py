# 신규(2026-12-02): NAVSIM 교사 재선택 머리 — tools/nusc_teacher_rerank/head.py 의 NAVSIM 판(docs/navsim_teacher_rerank_20261202.md §4).
#   같은 것: build_model(구조·초기화·게이트), 학습 루프(AdamW wd 0.01, warmup 200, 배치 256, 손실 = MSE(slot1) + BCE(slot2)), 격자(lr 2 × ep 2 × μ 6),
#           2 겹 교차 적합(겹 = fold_of(단위 키)), 겹별 X0 표준화, 선택 규칙(OOF 안전 ≤ 기준 + 0.01 %p 중 OOF 목적 최선, 동률 μ→lr→ep), 군 G/S/O.
#   수정(사본 차이, 라벨만): slot1 = −(후보 EPDMS − token 평균)(nuScenes: 모드 L2 − 평균), slot2 = 1[NC < 1](nuScenes: 모드 충돌),
#           목적 = 선택 후보 평균 EPDMS(EC 제외, 최대), 안전 = 선택 후보 NC 실패율; 단위 키 = 로그(nuScenes: 장면).
"""명령
  select <seed> <arm> : tune 로그 2 겹 교차 적합으로 (lr, ep, μ) 선택 → choice_s{s}_{arm}.json + 고른 값의 OOF 예측 oof_s{s}_{arm}.npz (held2·test 안 읽음)
  final  <seed> <arm> : 고른 값으로 tune 전체 학습 → held2·navtest·navhard 예측 저장(지표 계산 안 함) → final_s{s}_{arm}.npz
판정은 judge.py(머리 단독 / 스택 안 두 방식, 1 회).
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
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("nusc_rerank_head", os.path.join(ROOT, "tools", "nusc_teacher_rerank", "head.py"))
_NH = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_NH)
build_model = _NH.build_model   # nuScenes 통과본과 같은 구조(같은 함수 그대로)

W = os.environ.get("RERANK_W", os.path.join(ROOT, "results/navsim_teacher_rerank_20261202"))
LRS = [3e-4, 1e-3]
EPS = [6, 12]
MUS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
COL_TOL = 0.0001
BATCH = 256
APPLY = ("held2", "navtest", "navhard")


def metrics(EP, NCF, sel):
    ar = np.arange(len(sel))
    return float(EP[ar, sel].mean()), float(NCF[ar, sel].astype(np.float64).mean())


def load(seed, split):
    z = np.load(os.path.join(W, f"prep_s{seed}_{split}.npz"))
    return {k: z[k] for k in z.files}


def teacher_rows(z, arm):
    if arm == "S":
        return shuffle_rows(z["log"], z["trow"], seed=0)
    return z["trow"]


class Data:
    def __init__(self, z, arm, T, rowmap, stats=None, labels=True):
        import torch
        dev = "cuda"
        x0 = z["X0"].astype(np.float32)
        if stats is None:
            stats = (x0.reshape(-1, x0.shape[-1]).mean(0), x0.reshape(-1, x0.shape[-1]).std(0) + 1e-6)
        self.stats = stats
        self.x0 = torch.as_tensor((x0 - stats[0]) / stats[1], device=dev)
        self.q = torch.as_tensor(z["feat16"].astype(np.float32), device=dev)
        tr = teacher_rows(z, arm) if arm != "O" else z["trow"]
        self.tr = torch.as_tensor(rowmap[tr], device=dev)
        self.T = T
        if labels:
            e = z["epdms"].astype(np.float32)
            self.y = torch.as_tensor(-(e - e.mean(1, keepdims=True)), device=dev)
            self.c = torch.as_tensor(z["ncf"].astype(np.float32), device=dev)
        else:
            self.y = self.c = None

    def batch(self, ix):
        import torch
        ix = torch.as_tensor(ix, device="cuda")
        t = self.T[self.tr[ix]].float() if self.T is not None else None
        y = self.y[ix] if self.y is not None else None
        c = self.c[ix] if self.c is not None else None
        return self.x0[ix], self.q[ix], t, y, c


def train_eval(arm, dtr, tr_idx, dte_list, lr, eps, seed=0):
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


def load_T(rows):
    """필요한 행만 GPU 로(fp16). → (T, rowmap: 전역 행 → T 안 행)."""
    import torch
    meta = np.load(os.path.join(W, "teacher", "meta.npz"))
    if not os.path.exists(os.path.join(W, "teacher", "DONE")):
        raise SystemExit("교사 토큰 미완성")
    n = len(meta["tokens"]); ntok = int(meta["seg"][-1])
    mm = np.memmap(os.path.join(W, "teacher", "tok_pca256.f16"), np.float16, "r", shape=(n, ntok, 256))
    rows = np.unique(rows)
    rowmap = np.full(n, -1, np.int64); rowmap[rows] = np.arange(len(rows))
    T = torch.empty((len(rows), ntok, 256), dtype=torch.float16, device="cuda")
    for b in range(0, len(rows), 2000):
        T[b:b + 2000] = torch.from_numpy(np.ascontiguousarray(mm[rows[b:b + 2000]])).cuda()
    return T, rowmap


def pick(scores, EP, NCF, base_ncf):
    rows = []
    for (lr, ep), (lh, pc) in scores.items():
        for mu in MUS:
            sel = (lh + mu * pc).argmin(1)
            e, c = metrics(EP, NCF, sel)
            rows.append(dict(lr=lr, ep=ep, mu=mu, EPDMS=e, ncf=c))
    feas = [r for r in rows if r["ncf"] <= base_ncf + COL_TOL]
    key = lambda r: (-r["EPDMS"], r["mu"], r["lr"], r["ep"])
    best = min(feas, key=key) if feas else min(rows, key=lambda r: (r["ncf"], -r["EPDMS"], r["mu"], r["lr"], r["ep"]))
    return best, rows, bool(feas)


def cmd_select(seed, arm):
    z = load(seed, "tune")
    T, rowmap = load_T(z["trow"]) if arm != "O" else (None, np.arange(int(z["trow"].max()) + 1))
    n = len(z["tokens"]); ev = np.arange(n)
    fold = np.array([fold_of(c) for c in z["log"]])
    EP, NCF = z["epdms"], z["ncf"]
    base = metrics(EP, NCF, z["sel_dep"])
    oof = {(lr, ep): (np.zeros((n, 16)), np.zeros((n, 16))) for lr in LRS for ep in EPS}
    t0 = time.time()
    for k in range(2):
        tr = ev[fold != k]; te = ev[fold == k]
        x0 = z["X0"].astype(np.float32)
        st = (x0[tr].reshape(-1, x0.shape[-1]).mean(0), x0[tr].reshape(-1, x0.shape[-1]).std(0) + 1e-6)
        dk = Data(z, arm, T, rowmap, stats=st)
        for lr in LRS:
            out, _ = train_eval(arm, dk, tr, [(dk, te)], lr, EPS)
            for ep in EPS:
                oof[(lr, ep)][0][te] = out[ep][0][0]; oof[(lr, ep)][1][te] = out[ep][0][1]
        del dk
    best, rows, feas = pick(oof, EP, NCF, base[1])
    res = dict(seed=seed, arm=arm, n_tune=int(n), base_tune=dict(EPDMS=base[0], ncf=base[1]), choice=best, feasible=feas,
               rule="OOF NC 실패율 ≤ 배포 + 0.01%p 중 OOF 평균 EPDMS(EC 제외) 최대(같으면 작은 μ→lr→ep), 없으면 NC 실패율 최소",
               grid=rows, sec=time.time() - t0)
    json.dump(res, open(os.path.join(W, f"choice_s{seed}_{arm}.json"), "w"), indent=1)
    lh, pc = oof[(best["lr"], best["ep"])]
    np.savez(os.path.join(W, f"oof_s{seed}_{arm}.npz"), tokens=z["tokens"], l2hat=lh, pcol=pc, mu=best["mu"], lr=best["lr"], ep=best["ep"])
    print(f"[select s{seed} {arm}] 배포 tune EPDMS {base[0]:.4f} NC실패 {100 * base[1]:.3f}% → 선택 {best} (가능 {feas}) {time.time() - t0:.0f}s", flush=True)


def cmd_final(seed, arm):
    import torch
    ch = json.load(open(os.path.join(W, f"choice_s{seed}_{arm}.json")))["choice"]
    out_p = os.path.join(W, f"final_s{seed}_{arm}.npz")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 이미 있음 — 다시 만들지 않음")
    zt = load(seed, "tune"); zs = {sp: load(seed, sp) for sp in APPLY}
    rows = np.concatenate([zt["trow"]] + [zs[sp]["trow"] for sp in APPLY])
    T, rowmap = load_T(rows) if arm != "O" else (None, np.arange(int(rows.max()) + 1))
    dt = Data(zt, arm, T, rowmap)
    # 적용 분할의 S 군 섞기: 분할 안 로그 단위 순열(navtest·navhard 는 로그 키가 없어 token 자체가 단위가 되지 않도록 prep 로그 대신 아래 규칙)
    dl = []
    for sp in APPLY:
        z = zs[sp]
        if "log" not in z:
            z["log"] = logs_eval(sp, z["tokens"])
        dl.append((Data(z, arm, T, rowmap, stats=dt.stats, labels=False), np.arange(len(z["tokens"]))))
    out, m = train_eval(arm, dt, np.arange(len(zt["tokens"])), dl, ch["lr"], [ch["ep"]])
    torch.save(m.state_dict(), os.path.join(W, f"head_s{seed}_{arm}.pth"))
    h = hashlib.md5(open(os.path.join(W, f"head_s{seed}_{arm}.pth"), "rb").read()).hexdigest()
    g = float(torch.tanh(m.gate)) if m.use_t else None
    sv = dict(mu=ch["mu"], lr=ch["lr"], ep=ch["ep"], head_md5=h, gate=np.nan if g is None else g)
    for k, sp in enumerate(APPLY):
        lh, pc = out[ch["ep"]][k]
        sv[f"{sp}_l2hat"] = lh; sv[f"{sp}_pcol"] = pc; sv[f"{sp}_tokens"] = zs[sp]["tokens"]
    np.savez(out_p, **sv)
    print(f"[final s{seed} {arm}] 저장 {out_p} (머리 md5 {h}, tanh(g) {g}) — 지표는 judge 에서 1 회", flush=True)


def logs_eval(split, tokens):
    """navtest·navhard 로그 이름(섞기 단위) — infos 에서."""
    import pickle
    src = {"navtest": "data/infos/navsim_20261019/navsim_navtest.pkl",
           "navhard": "data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl"}[split]
    infos = pickle.load(open(os.path.join(ROOT, src), "rb"))["infos"]   # 체인이 만든 신뢰 출처 파일
    lg = {}
    for x in infos:
        t = x.get("navsim_token")
        if t is not None and x.get("is_eval_frame"):
            lg[t] = x["log_name"]
    miss = [t for t in tokens if t not in lg]
    if miss:
        raise RuntimeError(f"{split}: 로그를 모르는 token {len(miss)}")
    return np.array([lg[t] for t in tokens])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("seed", type=int); ap.add_argument("arm")
    a = ap.parse_args()
    allow = os.environ.get("RERANK_ALLOW_GPU", "3")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != allow:
        raise SystemExit(f"GPU{allow} 만(CUDA_VISIBLE_DEVICES={allow}; RERANK_ALLOW_GPU 로 변경)")
    if a.arm not in ("G", "S", "O"):
        raise SystemExit("arm 은 G/S/O")
    {"select": lambda: cmd_select(a.seed, a.arm), "final": lambda: cmd_final(a.seed, a.arm)}[a.cmd]()


if __name__ == "__main__":
    main()
