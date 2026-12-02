# 신규(2026-12-02): 행동 머리 — 선택(train 교차 적합)·최종 학습·val 1 회 판정. 사전 등록 docs/nusc_action_head_20261202.md.
"""명령
  select <seed> <arm> : train 장면 2 겹 교차 적합(fold_of(scene))으로 (lr, ls, ep) 선택 → choice_s{s}_{arm}.json   (val 을 읽지 않음)
  final  <seed> <arm> : 고른 값으로 train 전체 학습 → 머리·val 예측 토큰 저장(지표 계산 안 함) → final_s{s}_{arm}.npz
  judge               : 9 개 final 이 모두 있을 때 1 회만 → judge.json (이미 있으면 거부)
군: G(교사 행동 토큰) / S(장면 단위 고정점 없는 순열로 섞은 교사 토큰) / O(교사 cross-attn 없음 = 교사 없는 머리).
환경: ACTION_DS(기본 nusc) · ACTION_W(산출 폴더, 시험 전용) · ACTION_ALLOW_GPU(기본 3) · ACTION_DEVICE=cpu(시험 전용)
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
from common import GRID, SPECS, Codebook, Data, fold_of, step_weights, tok_acc, traj_metrics, train_eval  # noqa: E402

DS = os.environ.get("ACTION_DS", "nusc")
SPEC = SPECS[DS]
W = os.environ.get("ACTION_W", os.path.join(ROOT, "results/nusc_action_head_20261202"))
DEV = os.environ.get("ACTION_DEVICE", "cuda")
# 사전 등록 판정 문턱(문서 §5) — 결과 보기 전 고정
TH_DL2 = -0.005          # m, 평균 ΔL2(G−S), (G−O) 상한
TH_DACC = 0.005          # 평균 Δ top-1 정확도(G−S), (G−O) 하한(비율)
TH_DCOL = 0.0002         # 충돌 비열등 한계 +0.02 %p (비율)
PCT = 100 - 100 * 0.025 / 3   # 99.1667 (단측 2.5 %, Bonferroni 3)
NBOOT = 10000


def log(msg):
    print(msg, flush=True)


def load(seed, split):
    z = np.load(os.path.join(W, f"act_s{seed}_{split}.npz"))
    return {k: z[k] for k in z.files}


def load_T():
    import torch
    t = np.load(os.path.join(W, "teacher_act.npz"))["T"]
    return torch.as_tensor(t, device=DEV)


def decoded_l2(cb, pred_tok, gt):
    return traj_metrics(cb.decode_batch(pred_tok), gt, SPEC["horizons"])


def cmd_select(seed, arm):
    cb = Codebook(SPEC["codebook"], SPEC["K"])
    z = load(seed, "train"); T = load_T() if arm != "O" else None
    ev = np.where(z["ev"])[0]
    fold = np.array([fold_of(c) for c in z["scene"]])
    pos = {int(i): k for k, i in enumerate(ev)}
    oof = {}
    t0 = time.time()
    for k in range(2):
        tr = ev[fold[ev] != k]; te = ev[fold[ev] == k]
        d = Data(z, arm, T, tr, DEV)                      # X0 표준화 = 학습 겹 통계(누설 없음)
        ti = np.array([pos[int(i)] for i in te])
        for lr in GRID["lr"]:
            for ls in GRID["ls"]:
                out, _ = train_eval(arm, SPEC, d, tr, [(d, te)], lr, ls, GRID["eps"], log=log)
                for ep in GRID["eps"]:
                    oof.setdefault((lr, ls, ep), np.zeros((len(ev), SPEC["T"]), np.int64))[ti] = out[ep][0]
    rows = []
    gt = z["gt"][ev]; gtok = z["gt_tok"][ev]
    for (lr, ls, ep), p in oof.items():
        l2, _ = decoded_l2(cb, p, gt); acc, _ = tok_acc(p, gtok)
        rows.append(dict(lr=lr, ls=ls, ep=ep, L2=l2[-1], L2_h=l2[:-1], acc=float(acc.mean()), acc_step=acc.tolist()))
    best = min(rows, key=lambda r: (round(r["L2"], 6), -r["acc"], r["lr"], r["ls"], r["ep"]))
    res = dict(seed=seed, arm=arm, ds=DS, n_train_eval=int(len(ev)), choice=best, grid=rows,
               rule="OOF 복호 L2 avg 최소(같으면 정확도 높은 쪽 → 작은 lr → ls → ep)", sec=time.time() - t0)
    json.dump(res, open(os.path.join(W, f"choice_s{seed}_{arm}.json"), "w"), indent=1)
    log(f"[select s{seed} {arm}] 선택 lr {best['lr']} ls {best['ls']} ep {best['ep']} OOF L2 {best['L2']:.4f} acc {best['acc']:.4f} {time.time() - t0:.0f}s")


def cmd_final(seed, arm):
    import torch
    ch = json.load(open(os.path.join(W, f"choice_s{seed}_{arm}.json")))["choice"]
    out_p = os.path.join(W, f"final_s{seed}_{arm}.npz")
    if os.path.exists(out_p):
        raise SystemExit(f"{out_p} 이미 있음 — 다시 만들지 않음")
    zt = load(seed, "train")
    # 수정(2026-12-02): NAVSIM(navtest·navhard)처럼 1 회 판정 분할이 여럿인 경우 — ACTION_EVAL_SPLITS(기본 "val" = nuScenes 와 같은 동작·같은 저장 키)
    splits = os.environ.get("ACTION_EVAL_SPLITS", "val").split(",")
    zvs = [load(seed, sp) for sp in splits]
    T = load_T() if arm != "O" else None
    ev_t = np.where(zt["ev"])[0]
    dt = Data(zt, arm, T, ev_t, DEV)
    evals = [(Data(zv, arm, T, np.arange(len(zv["tokens"])), DEV).with_stats(dt.stats, zv), np.arange(len(zv["tokens"])))
             for zv in zvs]                                                                  # 판정 분할은 train 통계로 다시 표준화
    out, m = train_eval(arm, SPEC, dt, ev_t, evals, ch["lr"], ch["ls"], [ch["ep"]], log=log)
    hp = os.path.join(W, f"head_s{seed}_{arm}.pth")
    torch.save(m.state_dict(), hp)
    h = hashlib.md5(open(hp, "rb").read()).hexdigest()
    g = float(torch.tanh(m.gate)) if m.use_t else np.nan
    extra = {}
    if splits != ["val"]:
        for j, sp in enumerate(splits):
            extra[f"pred_{sp}"] = out[ch["ep"]][j]; extra[f"tokens_{sp}"] = zvs[j]["tokens"]
    np.savez(out_p, pred=out[ch["ep"]][0], lr=ch["lr"], ls=ch["ls"], ep=ch["ep"], head_md5=h, gate=g, tokens=zvs[0]["tokens"], **extra)
    log(f"[final s{seed} {arm}] 저장 {out_p} (머리 md5 {h}, tanh(g) {g}) — 지표는 judge 에서 1 회")


# ------------------------------------------------------------------ 판정(데이터셋별 충돌 계산만 다름)
def _coll_job(arg):
    import torch
    torch.set_num_threads(1)
    from tools.eval_nusc_planning import single_coll
    trajs, gt, fut = arg
    gc = single_coll(torch.as_tensor(gt).clone(), fut)
    return np.stack([(single_coll(torch.as_tensor(t).float().clone(), fut) & ~gc).numpy() for t in trajs]).astype(np.uint8)


def nusc_collisions(traj_sets, gt, tokens, workers=16):
    """traj_sets: {name: (n_ev, 6, 2)} → {name: (n_ev, 6) uint8}. 충돌 = obj_box_col(정답 궤적도 충돌하는 시점 제외), prep.py 와 같은 식."""
    import torch
    from multiprocessing import get_context
    sys.path.insert(0, ROOT)
    # 신뢰 자료(저장소 자체 기록 dump.pt, numpy 객체 포함 → weights_only=False). ACTION_COLL_DUMP = 스모크 전용(train 기록으로 대체해 val 을 보지 않음)
    dp = os.environ.get("ACTION_COLL_DUMP", os.path.join(ROOT, "results/nusc_teacher_rerank_20261201/dump_s0_val/dump.pt"))
    d = torch.load(dp, map_location="cpu", weights_only=False)
    fut = {s["token"]: s["fut"] for s in d["samples"]}
    names = list(traj_sets)
    jobs = [([traj_sets[k][i] for k in names], gt[i], fut[t]) for i, t in enumerate(tokens)]
    if any(j[2] is None for j in jobs):
        raise RuntimeError("평가 표본에 미래 상자 없음")
    with get_context("fork").Pool(workers) as pool:
        res = pool.map(_coll_job, jobs, chunksize=16)
    R = np.stack(res)                         # (n, len(names), 6)
    return {k: R[:, j] for j, k in enumerate(names)}


def cmd_judge():
    jp = os.path.join(W, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 이 이미 있다 — val 판정은 1 회")
    for s in range(3):
        for arm in "GSO":
            if not os.path.exists(os.path.join(W, f"final_s{s}_{arm}.npz")):
                raise SystemExit(f"final_s{s}_{arm} 없음")
    cb = Codebook(SPEC["codebook"], SPEC["K"]); hz = SPEC["horizons"]
    wt = step_weights(SPEC["T"], hz)
    tea = np.load(os.path.join(W, "teacher_act.npz"))
    z0 = load(0, "val"); ev = z0["ev"]; toks = z0["tokens"][ev]; scene = z0["scene"][ev]
    gt = z0["gt"][ev]; gtok = z0["gt_tok"][ev]
    trajs, tokp = {}, {}
    for s in range(3):
        zv = load(s, "val")
        if not (np.array_equal(zv["ev"], ev) and np.array_equal(zv["tokens"], z0["tokens"])):
            raise RuntimeError("시드마다 val 평가 표본이 다르다")
        trajs[f"B{s}"] = zv["plan_dep"][ev]
        for arm in "GSO":
            f = np.load(os.path.join(W, f"final_s{s}_{arm}.npz"))
            assert np.array_equal(f["tokens"], zv["tokens"])
            tokp[f"{arm}{s}"] = f["pred"][ev]
            trajs[f"{arm}{s}"] = cb.decode_batch(f["pred"][ev])
    em = tea["emitted"][z0["trow"][ev]]
    has_em = em[:, 0] >= 0
    if not has_em.all():
        raise RuntimeError(f"교사 Action 줄 없는 평가 표본 {int((~has_em).sum())}")
    trajs["T"] = cb.decode_batch(em); tokp["T"] = em
    trajs["GTtok"] = cb.decode_batch(gtok)
    col = nusc_collisions(trajs, gt, toks)
    R = dict(n_eval=int(ev.sum()), arms={}); per = {}
    for name, tr in trajs.items():
        l2, l2s = traj_metrics(tr, gt, hz)
        c = col[name].astype(np.float64)
        r = dict(L2=l2, col=[float(v) for v in [c.mean(0)[:h].mean() for h in hz]] + [float(np.mean([c.mean(0)[:h].mean() for h in hz]))])
        if name in tokp:
            a, a_s = tok_acc(tokp[name], gtok); r.update(acc_step=a.tolist(), acc=float(a.mean())); per[name + "_acc"] = a_s
        if name[0] in "GSOT" and name != "GTtok":
            s = int(name[1]) if len(name) > 1 else 0
            cons, _ = traj_metrics(tr, trajs[f"B{s}"], hz)
            ptok = np.stack([cb.tokenize(p.astype(np.float64)) for p in trajs[f"B{s}"]]) if f"Btok{s}" not in per else per[f"Btok{s}"]
            per[f"Btok{s}"] = ptok
            r.update(consist_L2_vs_plan=cons[-1], consist_tok_agree_vs_plan=float((tokp[name] == ptok).mean()))
        per[name + "_l2"] = l2s; per[name + "_col"] = (c * wt).sum(1)
        R["arms"][name] = r
    g = lambda a, k: np.array([R["arms"][f"{a}{s}"][k][-1] if isinstance(R["arms"][f"{a}{s}"][k], list) else R["arms"][f"{a}{s}"][k] for s in range(3)])
    dS, dO = g("G", "L2") - g("S", "L2"), g("G", "L2") - g("O", "L2")
    aS, aO = g("G", "acc") - g("S", "acc"), g("G", "acc") - g("O", "acc")
    cO = g("G", "col") - g("O", "col"); dB = g("G", "L2") - g("B", "L2")
    sc = np.unique(scene); rows = {c: np.where(scene == c)[0] for c in sc}; cnt = np.array([len(rows[c]) for c in sc])
    rng = np.random.default_rng(0); KK = rng.integers(0, len(sc), (NBOOT, len(sc)))
    P = {}
    for name, (a1, a0, m) in dict(L2_GS=("G", "S", "l2"), L2_GO=("G", "O", "l2"), col_GO=("G", "O", "col"), L2_GB=("G", "B", "l2")).items():
        dv = np.mean([per[f"{a1}{s}_{m}"] - per[f"{a0}{s}_{m}"] for s in range(3)], 0)
        sums = np.array([dv[rows[c]].sum() for c in sc])
        bs = sums[KK].sum(1) / cnt[KK].sum(1)
        P[name] = dict(mean=float(dv.mean()), upper=float(np.percentile(bs, PCT)), lower=float(np.percentile(bs, 100 - PCT)))
    c1 = bool(dS.mean() <= TH_DL2 and (dS < 0).all() and dO.mean() <= TH_DL2 and (dO < 0).all())
    c2 = bool(aS.mean() >= TH_DACC and (aS > 0).all() and aO.mean() >= TH_DACC and (aO > 0).all())
    c3 = bool(P["L2_GS"]["upper"] < 0 and P["L2_GO"]["upper"] < 0 and P["col_GO"]["upper"] <= TH_DCOL)
    R.update(dL2_G_S=dS.tolist(), dL2_G_O=dO.tolist(), dacc_G_S=aS.tolist(), dacc_G_O=aO.tolist(), dcol_G_O=cO.tolist(),
             diag_dL2_G_B=dB.tolist(), boot=P, c1_L2_attrib=c1, c2_acc_attrib=c2, c3_noise_col=c3, PASS=bool(c1 and c2 and c3),
             rule=f"§5: C1 평균 ΔL2(G−S),(G−O) ≤ {TH_DL2} & 세 시드 < 0; C2 평균 Δacc ≥ {TH_DACC} & 세 시드 > 0; "
                  f"C3 장면 부트스트랩 {PCT:.2f} 백분위 ΔL2 < 0 (S,O), Δcol(G−O) ≤ {TH_DCOL}. G−B 는 진단",
             time=time.strftime("%F %T"))
    json.dump(R, open(jp, "w"), indent=1)
    log(f"ΔL2 G−S {dS.round(4)} G−O {dO.round(4)} | Δacc G−S {aS.round(4)} G−O {aO.round(4)} | Δcol G−O {(100 * cO).round(4)}%p | "
        f"G−B(진단) {dB.round(4)} | boot {json.dumps(P)} → C1 {c1} C2 {c2} C3 {c3} → {'PASS' if R['PASS'] else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("seed", nargs="?", type=int); ap.add_argument("arm", nargs="?")
    a = ap.parse_args()
    allow = os.environ.get("ACTION_ALLOW_GPU", "3")
    if a.cmd != "judge" and DEV == "cuda" and os.environ.get("CUDA_VISIBLE_DEVICES") != allow:
        raise SystemExit(f"GPU{allow} 만(CUDA_VISIBLE_DEVICES={allow}; ACTION_ALLOW_GPU 로 변경)")
    if a.arm is not None and a.arm not in ("G", "S", "O"):
        raise SystemExit("arm 은 G/S/O")
    {"select": lambda: cmd_select(a.seed, a.arm), "final": lambda: cmd_final(a.seed, a.arm), "judge": cmd_judge}[a.cmd]()


if __name__ == "__main__":
    main()
