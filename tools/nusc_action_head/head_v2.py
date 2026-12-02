# 신규(2026-12-02): 행동 토큰 주행 머리 v2 — prep(nuScenes)·select(train 교차 적합)·final·judge(val 1 회). 사전 등록 docs/action_head_v2_20261202.md.
"""v1(head.py) 과 다른 점만:
  (1) 출력 = 교사 어휘 토큰 + 조각별 연속 보정 ρ (v2.py), 복호 = forward_stop 코드북 + ρ  → 이 복호 궤적이 곧 주행 출력.
  (2) 앵커: X0 에 배포 계획 선택기의 모드별 점수(nuScenes = 교사 재선택 머리 G; train 은 장면 2 겹 OOF, val 은 배포 final)
      [점수, 순위, 선택 표시] 3 열을 더한다 — 세 군(G/S/O) 공통 입력이므로 군 차이는 행동 머리의 교사 경로 몫만 잰다.
  (3) 손실 = 단계별 CE(+ls) + SmoothL1(ρ̂/ρmax, ρ*/ρmax) (λ = 1 고정), 선택 기준 = OOF v2 복호 L2 avg 최소(v1 과 같은 순서 규칙).
명령: prep <seed> · select <seed> <arm> · final <seed> <arm> · judge
환경: ACTION_DS(기본 nusc) · ACTION_W(기본 results/nusc_action_head_v2_20261202) · ACTION_ALLOW_GPU(기본 3) · ACTION_EVAL_SPLITS(기본 val)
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
sys.path.insert(0, HERE)
from common import GRID, SPECS, BATCH, WARM, Codebook, Data, fold_of, step_weights, tok_acc, traj_metrics  # noqa: E402
import v2  # noqa: E402

DS = os.environ.get("ACTION_DS", "nusc")
SPEC = SPECS[DS]
W = os.environ.get("ACTION_W", os.path.join(ROOT, "results/nusc_action_head_v2_20261202"))
V1 = os.path.join(ROOT, "results/nusc_action_head_20261202")
DEV = os.environ.get("ACTION_DEVICE", "cuda")
SPLITS = os.environ.get("ACTION_EVAL_SPLITS", "val").split(",")
LAM = 1.0
# 채택 규칙(사용자 완화 규칙, 결과 보기 전 고정 — 문서 §5)
TH_DL2 = -0.005
TH_DACC = 0.005          # 보고용(원 엄격 규칙 판정)
TH_DCOL = 0.0002         # 보고용(원 엄격 규칙 판정)
PCT = 100 - 100 * 0.025 / 3
NBOOT = 10000


def log(m):
    print(m, flush=True)


def load(seed, split):
    z = np.load(os.path.join(W, f"act_s{seed}_{split}.npz"))
    return {k: z[k] for k in z.files}


def load_T():
    import torch
    return torch.as_tensor(np.load(os.path.join(W, "teacher_act.npz"))["T"], device=DEV)


def anchor_cols(score):
    """score (n,16) 작을수록 선택 → [점수, 순위, 선택 표시] (n,16,3)"""
    # 수정(2026-12-02 21시): 동점이면 배포 선택(argmax = 앞 번호)과 같게 안정 정렬. 기본 quicksort 는 B2D train 동점 1 표본에서 뒤 번호를 0 순위로 둠.
    rank = np.argsort(np.argsort(score, 1, kind="stable"), 1, kind="stable").astype(np.float32)
    sel = (rank == 0).astype(np.float32)
    return np.stack([score.astype(np.float32), rank, sel], -1)


def cmd_prep(seed):
    """nuScenes: v1 act 파일 + 재선택 머리 점수(rr_s{s}.npz) → v2 act 파일(X0 + 앵커 3 열, ρ* 목표, 앵커 궤적)."""
    import shutil
    cb = Codebook(SPEC["codebook"], SPEC["K"])
    rr = np.load(os.path.join(W, f"rr_s{seed}.npz"))
    if not os.path.exists(os.path.join(W, "teacher_act.npz")):
        shutil.copy(os.path.join(V1, "teacher_act.npz"), os.path.join(W, "teacher_act.npz"))
    for split in ("train", "val"):
        z = dict(np.load(os.path.join(V1, f"act_s{seed}_{split}.npz")))
        p = np.load(os.path.join(ROOT, f"results/nusc_teacher_rerank_20261201/prep_s{seed}_{split}.npz"))
        sc = rr[f"score_{split}"]
        assert np.array_equal(rr[f"tokens_{split}"], z["tokens"]) and np.array_equal(p["tokens"], z["tokens"])
        z["X0"] = np.concatenate([z["X0"], anchor_cols(sc)], -1)
        ar = np.arange(len(sc)); z["plan_anchor"] = p["reg"][ar, sc.argmin(1)].astype(np.float32)   # 배포 계획 = 재선택 머리 선택 궤적
        rho = np.zeros(z["gt"].shape, np.float32); ev = z["ev"]
        rho[ev] = v2.rho_target(cb.book, z["gt_tok"][ev], z["gt"][ev].astype(np.float64))
        z["rho"] = rho
        np.savez(os.path.join(W, f"act_s{seed}_{split}.npz"), **z)
        log(f"[prep v2 s{seed} {split}] n {len(sc)} X0 {z['X0'].shape} ρ* |·| p99 {np.percentile(np.abs(rho[ev]), 99):.4f}")


class DataV2(Data):
    def __init__(self, z, arm, Tt, idx_fit, device):
        import torch
        super().__init__(z, arm, Tt, idx_fit, device)
        self.rho = torch.as_tensor(z["rho"].astype(np.float32), device=device)
        self.stop = torch.as_tensor(v2.fs_book(Codebook(SPEC["codebook"], SPEC["K"]).book)[1], device=device)

    def batch2(self, ix):
        import torch
        x0, q, t, y = self.batch(ix)
        return x0, q, t, y, self.rho[torch.as_tensor(ix, device=self.dev)]


def train_eval(arm, d_tr, tr_idx, evals, lr, ls, eps, seed=0):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = v2.build_model_v2(arm, d_tr.x0.shape[-1], SPEC["K"], SPEC["T"], SPEC["n_teacher"],
                          d_t=d_tr.T.shape[-1] if d_tr.T is not None else 256).to(d_tr.dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    steps_ep = int(np.ceil(len(tr_idx) / BATCH)); step = 0; out = {}
    for ep in range(1, max(eps) + 1):
        m.train(); perm = rng.permutation(tr_idx); tot = 0.0
        for b in range(steps_ep):
            x0, q, t, y, r = d_tr.batch2(perm[b * BATCH:(b + 1) * BATCH])
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / WARM)
            lo, rh = m(x0, q, t)
            mask = (~d_tr.stop[y]).float().unsqueeze(-1)          # 정지 토큰 단계는 보정을 쓰지 않으므로 손실에서 뺌(목표도 0)
            lr_ = (F.smooth_l1_loss(rh / v2.RHO_MAX, r / v2.RHO_MAX, reduction="none") * mask).sum() / mask.sum().clamp(min=1) / 2
            loss = F.cross_entropy(lo.reshape(-1, lo.shape[-1]), y.reshape(-1), label_smoothing=ls) + LAM * lr_
            if not torch.isfinite(loss):
                raise RuntimeError(f"비유한 손실 ep {ep} step {step}")   # 건너뛰지 않음
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1; tot += float(loss)
        if ep in eps:
            m.eval(); res = []
            with torch.no_grad():
                for d, idx in evals:
                    P, R = [], []
                    for b in range(0, len(idx), 1024):
                        x0, q, t, _ = d.batch(idx[b:b + 1024])
                        lo, rh = m(x0, q, t); P.append(lo.argmax(-1).cpu().numpy()); R.append(rh.cpu().numpy())
                    res.append((np.concatenate(P), np.concatenate(R)))
            out[ep] = res
            g = float(torch.tanh(m.gate)) if m.use_t else None
            log(f"  [{arm} lr {lr:g} ls {ls}] ep {ep} 평균 손실 {tot / steps_ep:.4f} tanh(g) {g}")
    return out, m


def cmd_select(seed, arm):
    cb = Codebook(SPEC["codebook"], SPEC["K"])
    z = load(seed, "train"); T = load_T() if arm != "O" else None
    ev = np.where(z["ev"])[0]
    fold = np.array([fold_of(c) for c in z["scene"]]); pos = {int(i): k for k, i in enumerate(ev)}
    oof = {}; t0 = time.time()
    for k in range(2):
        tr = ev[fold[ev] != k]; te = ev[fold[ev] == k]
        d = DataV2(z, arm, T, tr, DEV); ti = np.array([pos[int(i)] for i in te])
        for lr in GRID["lr"]:
            for ls in GRID["ls"]:
                out, _ = train_eval(arm, d, tr, [(d, te)], lr, ls, GRID["eps"])
                for ep in GRID["eps"]:
                    o = oof.setdefault((lr, ls, ep), [np.zeros((len(ev), SPEC["T"]), np.int64), np.zeros((len(ev), SPEC["T"], 2))])
                    o[0][ti] = out[ep][0][0]; o[1][ti] = out[ep][0][1]
    rows = []; gt = z["gt"][ev]; gtok = z["gt_tok"][ev]
    for (lr, ls, ep), (p, r) in oof.items():
        l2, _ = traj_metrics(v2.decode_v2(cb.book, p, r), gt, SPEC["horizons"]); acc, _ = tok_acc(p, gtok)
        rows.append(dict(lr=lr, ls=ls, ep=ep, L2=l2[-1], L2_h=l2[:-1], acc=float(acc.mean())))
    best = min(rows, key=lambda r: (round(r["L2"], 6), -r["acc"], r["lr"], r["ls"], r["ep"]))
    json.dump(dict(seed=seed, arm=arm, ds=DS, n_train_eval=int(len(ev)), choice=best, grid=rows,
                   rule="OOF v2 복호 L2 avg 최소(같으면 정확도 → 작은 lr → ls → ep)", sec=time.time() - t0),
              open(os.path.join(W, f"choice_s{seed}_{arm}.json"), "w"), indent=1)
    log(f"[select s{seed} {arm}] 선택 lr {best['lr']} ls {best['ls']} ep {best['ep']} OOF L2 {best['L2']:.4f} acc {best['acc']:.4f} {time.time() - t0:.0f}s")


def cmd_final(seed, arm):
    import torch
    ch = json.load(open(os.path.join(W, f"choice_s{seed}_{arm}.json")))["choice"]
    out_p = os.path.join(W, f"final_s{seed}_{arm}.npz")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 이미 있음")
    zt = load(seed, "train"); zvs = [load(seed, sp) for sp in SPLITS]
    T = load_T() if arm != "O" else None
    ev_t = np.where(zt["ev"])[0]; dt = DataV2(zt, arm, T, ev_t, DEV)
    evals = [(DataV2(zv, arm, T, np.arange(len(zv["tokens"])), DEV).with_stats(dt.stats, zv), np.arange(len(zv["tokens"]))) for zv in zvs]
    out, m = train_eval(arm, dt, ev_t, evals, ch["lr"], ch["ls"], [ch["ep"]])
    hp = os.path.join(W, f"head_s{seed}_{arm}.pth"); torch.save(m.state_dict(), hp)
    h = hashlib.md5(open(hp, "rb").read()).hexdigest(); g = float(torch.tanh(m.gate)) if m.use_t else np.nan
    sv = {}
    for j, sp in enumerate(SPLITS):
        sv[f"pred_{sp}"], sv[f"rho_{sp}"] = out[ch["ep"]][j]; sv[f"tokens_{sp}"] = zvs[j]["tokens"]
    np.savez(out_p, lr=ch["lr"], ls=ch["ls"], ep=ch["ep"], head_md5=h, gate=g, **sv)
    log(f"[final s{seed} {arm}] 저장 {out_p} (머리 md5 {h}, tanh(g) {g}) — 지표는 judge 에서 1 회")


def cmd_judge_nusc():
    sys.path.insert(0, os.path.join(ROOT))
    import head as H1                       # v1 의 nuScenes 충돌 계산(공식 평가기 single_coll) 재사용
    jp = os.path.join(W, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 이 이미 있다 — val 판정은 1 회")
    for s in range(3):
        for arm in "GSO":
            if not os.path.exists(os.path.join(W, f"final_s{s}_{arm}.npz")):
                raise SystemExit(f"final_s{s}_{arm} 없음")
    cb = Codebook(SPEC["codebook"], SPEC["K"]); hz = SPEC["horizons"]; wt = step_weights(SPEC["T"], hz)
    z0 = load(0, "val"); ev = z0["ev"]; toks = z0["tokens"][ev]; scene = z0["scene"][ev]; gt = z0["gt"][ev]; gtok = z0["gt_tok"][ev]
    trajs, tokp = {}, {}
    for s in range(3):
        zv = load(s, "val")
        assert np.array_equal(zv["ev"], ev) and np.array_equal(zv["tokens"], z0["tokens"])
        trajs[f"B{s}"] = zv["plan_anchor"][ev]          # 현재 배포 계획(교사 재선택 머리) — 보고용 비교
        trajs[f"P{s}"] = zv["plan_dep"][ev]             # 원 배포 계획(MCMC SFT 선택) — 진단
        for arm in "GSO":
            f = np.load(os.path.join(W, f"final_s{s}_{arm}.npz")); assert np.array_equal(f["tokens_val"], zv["tokens"])
            tokp[f"{arm}{s}"] = f["pred_val"][ev]
            trajs[f"{arm}{s}"] = v2.decode_v2(cb.book, f["pred_val"][ev], f["rho_val"][ev])
            trajs[f"{arm}{s}_tokonly"] = v2.decode_v2(cb.book, f["pred_val"][ev])   # 진단: 보정 없이 토큰만
    trajs["GTtok_v2"] = v2.decode_v2(cb.book, gtok, z0["rho"][ev]); trajs["GTtok_fs"] = v2.decode_v2(cb.book, gtok)
    H1.ROOT = ROOT
    col = H1.nusc_collisions(trajs, gt, toks)
    R = dict(n_eval=int(ev.sum()), arms={}); per = {}
    for name, tr in trajs.items():
        l2, l2s = traj_metrics(tr, gt, hz); c = col[name].astype(np.float64)
        cs = [float(c.mean(0)[:h].mean()) for h in hz]; r = dict(L2=l2, col=cs + [float(np.mean(cs))])
        if name in tokp:
            a, _ = tok_acc(tokp[name], gtok); r.update(acc_step=a.tolist(), acc=float(a.mean()))
            cons, _ = traj_metrics(tr, trajs[f"B{name[1]}"], hz); r["consist_L2_vs_plan"] = cons[-1]
        per[name + "_l2"] = l2s; per[name + "_col"] = (c * wt).sum(1); R["arms"][name] = r
    g = lambda a, k: np.array([R["arms"][f"{a}{s}"][k][-1] if isinstance(R["arms"][f"{a}{s}"][k], list) else R["arms"][f"{a}{s}"][k] for s in range(3)])
    dS, dO = g("G", "L2") - g("S", "L2"), g("G", "L2") - g("O", "L2")
    aS, aO = g("G", "acc") - g("S", "acc"), g("G", "acc") - g("O", "acc")
    cO = g("G", "col") - g("O", "col"); dB = g("G", "L2") - g("B", "L2"); cB = g("G", "col") - g("B", "col")
    sc = np.unique(scene); rows = {c: np.where(scene == c)[0] for c in sc}; cnt = np.array([len(rows[c]) for c in sc])
    KK = np.random.default_rng(0).integers(0, len(sc), (NBOOT, len(sc))); P = {}
    for nm, (a1, a0, mm) in dict(L2_GS=("G", "S", "l2"), L2_GO=("G", "O", "l2"), col_GO=("G", "O", "col"), L2_GB=("G", "B", "l2"), col_GB=("G", "B", "col")).items():
        dv = np.mean([per[f"{a1}{s}_{mm}"] - per[f"{a0}{s}_{mm}"] for s in range(3)], 0)
        sums = np.array([dv[rows[c]].sum() for c in sc]); bs = sums[KK].sum(1) / cnt[KK].sum(1)
        P[nm] = dict(mean=float(dv.mean()), upper=float(np.percentile(bs, PCT)), lower=float(np.percentile(bs, 100 - PCT)))
    adopt = bool(dS.mean() <= TH_DL2 and (dS < 0).all() and dO.mean() <= TH_DL2 and (dO < 0).all()
                 and P["L2_GS"]["upper"] < 0 and P["L2_GO"]["upper"] < 0)
    strict = bool(adopt and aS.mean() >= TH_DACC and (aS > 0).all() and aO.mean() >= TH_DACC and (aO > 0).all() and P["col_GO"]["upper"] <= TH_DCOL)
    R.update(dL2_G_S=dS.tolist(), dL2_G_O=dO.tolist(), dacc_G_S=aS.tolist(), dacc_G_O=aO.tolist(), dcol_G_O=cO.tolist(),
             report_dL2_G_vs_plan=dB.tolist(), report_dcol_G_vs_plan=cB.tolist(), boot=P, ADOPT=adopt, strict_v1_rule_PASS=strict,
             rule="§5 v2: 채택 = 평균 ΔL2(G−S),(G−O) ≤ −0.005 · 세 시드 < 0 · 장면 부트스트랩 99.17 % 상한 < 0. 충돌·정확도·계획 대비는 보고만",
             time=time.strftime("%F %T"))
    json.dump(R, open(jp, "w"), indent=1)
    m = lambda a, k: float(np.mean(g(a, k)))
    log(f"L2 G {m('G','L2'):.4f} S {m('S','L2'):.4f} O {m('O','L2'):.4f} 계획(재선택) {m('B','L2'):.4f} | col% G {100*m('G','col'):.4f} O {100*m('O','col'):.4f} "
        f"계획 {100*m('B','col'):.4f} | acc G {m('G','acc'):.4f} | ΔL2 G−S {dS.round(4)} G−O {dO.round(4)} | boot {json.dumps(P)} → ADOPT {adopt} (엄격 {strict})")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("seed", nargs="?", type=int); ap.add_argument("arm", nargs="?")
    a = ap.parse_args()
    allow = os.environ.get("ACTION_ALLOW_GPU", "3")
    if a.cmd in ("select", "final") and DEV == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") != allow:
        raise SystemExit(f"GPU{allow} 만")
    if a.arm is not None and a.arm not in ("G", "S", "O"):
        raise SystemExit("arm 은 G/S/O")
    {"prep": lambda: cmd_prep(a.seed), "select": lambda: cmd_select(a.seed, a.arm), "final": lambda: cmd_final(a.seed, a.arm),
     "judge": cmd_judge_nusc}[a.cmd]()


if __name__ == "__main__":
    main()
