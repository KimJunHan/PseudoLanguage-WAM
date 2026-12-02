# 신규(2026-12-02): TGF-P1 — 교사 생성 미래 Gaussian 점유로 재선택 머리(G) 후보 재채점. 추론 전용(학습 매개변수 0, 고르는 값 λ 1 개).
#   사전 등록 docs/teacher_gaussian_perception_meanflow_20261202.md §4.1. 기존 소스 무수정(tools/nusc_teacher_rerank/head.py 는 import 만).
"""명령
  oof <seed>        : (GPU) 통과본 G 머리를 고른 (lr, ep) 로 장면 2 겹 교차 적합 → train OOF l2hat·pcol → oof_s{s}_G.npz
  occ <seed> <split>: (CPU) 후보 16 × 경로점 6 의 시각 일치 교사 미래 Gaussian 자차 상자 점유 → occ_s{s}_{split}.npz (군 T·S, 모드 고정)
  screen            : (CPU, train 만) λ 를 OOF 로 군 T·S 각각 선택 → screen.json(§4.1 S1–S3 판정)
  judge             : (CPU, val 1 회) screen 통과 때만 → judge.json
점수 = l2hat + μ·pcol + λ·c_k, c_k = Σ_j WT_j·A_k(τ_j)(평가기 L2 avg 와 같은 시점 가중), τ_j = 0.5(j+1) s.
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
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "nusc_teacher_rerank"))
import head as RH  # noqa: E402
from tools.teacher_gauss_future import future_field as FF  # noqa: E402

OUT = os.environ.get("TGF_OUT", os.path.join(ROOT, "results/teacher_gauss_future_20261202"))   # 새 교사 기하 재선별은 새 폴더
RW = RH.W
LAMS = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
TAU = 0.5 * np.arange(1, 7)
PREREG = os.path.join(OUT, "prereg.json")


def mode():
    return json.load(open(PREREG))["future_mode"]


def cmd_oof(seed):
    z = RH.load(seed, "train"); T = RH.load_T()
    ch = json.load(open(os.path.join(RW, f"choice_s{seed}_G.json")))["choice"]
    ev = np.where(z["ev"])[0]
    fold = np.array([RH.fold_of(c) for c in z["scene"]])
    lh = np.zeros((len(ev), 16)); pc = np.zeros((len(ev), 16)); pos = {int(i): k for k, i in enumerate(ev)}
    for k in range(2):
        tr = ev[fold[ev] != k]; te = ev[fold[ev] == k]
        x0 = z["X0"].astype(np.float32)
        st = (x0[tr].reshape(-1, x0.shape[-1]).mean(0), x0[tr].reshape(-1, x0.shape[-1]).std(0) + 1e-6)
        dk = RH.Data(z, "G", T, stats=st)
        out, _ = RH.train_eval("G", dk, tr, [(dk, te)], ch["lr"], [ch["ep"]])
        ti = np.array([pos[int(i)] for i in te])
        lh[ti], pc[ti] = out[ch["ep"]][0]
    sel = (lh + ch["mu"] * pc).argmin(1)
    l2, col = RH.metrics(z["L2"][ev], z["COL"][ev], sel)
    np.savez(os.path.join(OUT, f"oof_s{seed}_G.npz"), l2hat=lh, pcol=pc, mu=ch["mu"], ev=ev, tokens=z["tokens"][ev])
    print(f"[oof s{seed}] OOF L2 {l2:.4f} col {100 * col:.4f}% (choice 기록 {ch['L2']:.4f}/{100 * ch['col']:.4f}%)", flush=True)


def cmd_occ(seed, split):
    import torch
    torch.set_num_threads(8)
    z = RH.load(seed, split)
    m = mode()
    fld = FF.nusc_future_field(list(z["tokens"]), m)
    rows_S = RH.shuffle_rows(z["scene"], np.arange(len(z["tokens"])), seed=0)
    out = {}
    for arm, rows in (("T", np.arange(len(z["tokens"]))), ("S", rows_S)):
        f = FF.take(fld, rows)
        A = np.zeros(z["L2"].shape, np.float32)
        for b in range(0, len(rows), 2000):
            ft = FF.to_torch(FF.take(f, slice(b, b + 2000)))
            tr = torch.as_tensor(z["reg"][b:b + 2000].astype(np.float32))
            A[b:b + 2000] = FF.ego_occupancy(tr, ft, TAU).numpy()
        out[arm] = A
    same = (z["scene"] == z["scene"][rows_S]).sum()
    if same:
        raise RuntimeError(f"섞기 공여가 같은 장면 {same} 개")
    np.savez(os.path.join(OUT, f"occ_s{seed}_{split}.npz"), geom=FF.GEOM, calib=FF.CALIB, A_T=out["T"], A_S=out["S"], tokens=z["tokens"], mode=m, rows_S=rows_S)
    print(f"[occ s{seed} {split}] mode {m} 평균 점유 T {out['T'].mean():.4f} S {out['S'].mean():.4f}", flush=True)


def cost(A):
    return (A * RH.WT[None, None]).sum(-1)


def pick_lam(lh, pc, mu, c, L2, COL):
    base = RH.metrics(L2, COL, (lh + mu * pc).argmin(1))
    rows = []
    for lam in LAMS:
        sel = (lh + mu * pc + lam * c).argmin(1)
        l2, col = RH.metrics(L2, COL, sel)
        rows.append(dict(lam=lam, L2=l2, col=col))
    feas = [r for r in rows if r["col"] <= base[1]]
    best = min(feas, key=lambda r: (r["L2"], r["lam"]))
    return best, rows, base


def cmd_screen():
    pre = json.load(open(PREREG))
    R = dict(seeds={}, prereg_sha256=pre["sha256"])
    for s in range(3):
        o = np.load(os.path.join(OUT, f"oof_s{s}_G.npz")); z = RH.load(s, "train"); oc = np.load(os.path.join(OUT, f"occ_s{s}_train.npz"))
        ev = o["ev"]; L2, COL = z["L2"][ev], z["COL"][ev]
        r = {}
        for arm in "TS":
            c = cost(oc[f"A_{arm}"][ev])
            best, rows, base = pick_lam(o["l2hat"], o["pcol"], float(o["mu"]), c, L2, COL)
            r[arm] = dict(best=best, grid=rows)
        r["O"] = dict(L2=base[0], col=base[1])
        R["seeds"][f"s{s}"] = r
    g = lambda a, k: np.array([R["seeds"][f"s{s}"][a]["best"][k] for s in range(3)])  # noqa: E731
    gO = lambda k: np.array([R["seeds"][f"s{s}"]["O"][k] for s in range(3)])  # noqa: E731
    dTO, dTS = g("T", "L2") - gO("L2"), g("T", "L2") - g("S", "L2")
    dcTO, dcTS = g("T", "col") - gO("col"), g("T", "col") - g("S", "col")
    # §4.1 S1 효과(L2 또는 충돌), S2 교사 귀속, S3 비열등
    s1 = bool((dTO.mean() <= -0.003 and (dTO < 0).all()) or (100 * dcTO.mean() <= -0.003 and (dcTO < 0).all() and dTO.mean() <= 0.002))
    s2 = bool(((dTS < 0).all() and dTS.mean() <= -0.002) or ((dcTS < 0).all() and dTS.mean() <= 0.002))
    s3 = bool(dTO.mean() <= 0.002 and 100 * dcTO.mean() <= 0.002)
    R.update(dL2_T_O=dTO.tolist(), dL2_T_S=dTS.tolist(), dcol_T_O_pctpt=(100 * dcTO).tolist(), dcol_T_S_pctpt=(100 * dcTS).tolist(),
             lam_T=g("T", "lam").tolist(), S1=s1, S2=s2, S3=s3, PASS=bool(s1 and s2 and s3), time=time.strftime("%F %T"))
    json.dump(R, open(os.path.join(OUT, "screen_p1.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k != "seeds"}), flush=True)


def cmd_judge():
    jp = os.path.join(OUT, "judge_p1.json")
    if os.path.exists(jp):
        raise SystemExit("judge_p1.json 이미 있음 — val 1 회")
    sc = json.load(open(os.path.join(OUT, "screen_p1.json")))
    if not sc["PASS"]:
        raise SystemExit("train 선별 불통과 — val 을 보지 않는다")
    pre = json.load(open(PREREG))
    doc = os.path.join(ROOT, pre["doc"])
    if hashlib.sha256(open(doc, "rb").read().split(b"\n<!-- PREREG-END -->")[0]).hexdigest() != pre["sha256"]:
        raise SystemExit("사전 등록 문서 해시 불일치")
    per = {}; R = dict(seeds={})
    for s in range(3):
        zv = RH.load(s, "val"); ev = zv["ev"]; L2, COL = zv["L2"][ev], zv["COL"][ev]
        f = np.load(os.path.join(RW, f"final_s{s}_G.npz")); oc = np.load(os.path.join(OUT, f"occ_s{s}_val.npz"))
        assert (f["tokens"] == zv["tokens"]).all() and (oc["tokens"] == zv["tokens"]).all()
        mu = float(f["mu"]); ar = np.arange(int(ev.sum())); r = {}
        for arm, lam in (("O", 0.0), ("T", sc["seeds"][f"s{s}"]["T"]["best"]["lam"]), ("S", sc["seeds"][f"s{s}"]["S"]["best"]["lam"])):
            c = cost(oc["A_T" if arm != "S" else "A_S"])[ev]
            sel = (f["l2hat"][ev] + mu * f["pcol"][ev] + lam * c).argmin(1)
            l2, col = RH.metrics(L2, COL, sel); r[arm] = dict(L2=l2, col=col, lam=lam)
            per.setdefault(arm, []).append(((L2[ar, sel] * RH.WT).sum(1), (COL[ar, sel] * RH.WT).sum(1)))
        R["seeds"][f"s{s}"] = r
    scene = RH.load(0, "val")["scene"][RH.load(0, "val")["ev"]]
    u = np.unique(scene); rows = {c: np.where(scene == c)[0] for c in u}
    rng = np.random.default_rng(0); P = {}
    for nm, (a1, a0) in dict(TO=("T", "O"), TS=("T", "S")).items():
        for j, met in enumerate(("L2", "col")):
            dv = np.mean([per[a1][s][j] - per[a0][s][j] for s in range(3)], 0)
            sums = np.array([dv[rows[c]].sum() for c in u]); cnt = np.array([len(rows[c]) for c in u])
            bs = [sums[k].sum() / cnt[k].sum() for k in (rng.integers(0, len(u), len(u)) for _ in range(10000))]
            P[f"{nm}_{met}"] = dict(mean=float(dv.mean()), p99_17=float(np.percentile(bs, 99.1667)), p97_5=float(np.percentile(bs, 97.5)))
    g = lambda a, k: np.array([R["seeds"][f"s{s}"][a][k] for s in range(3)])  # noqa: E731
    dL = g("T", "L2") - g("O", "L2"); dc = g("T", "col") - g("O", "col")
    l2win = bool(dL.mean() <= -0.003 and (dL < 0).all() and P["TO_L2"]["p99_17"] < 0 and P["TO_col"]["p97_5"] <= 0.0002)
    colwin = bool((dc < 0).all() and P["TO_col"]["p99_17"] < 0 and P["TO_L2"]["p97_5"] <= 0.005)
    attrib = bool(P["TS_L2"]["p99_17"] < 0 if l2win else P["TS_col"]["p99_17"] < 0)
    R.update(boot=P, dL2_T_O=dL.tolist(), dcol_T_O_pctpt=(100 * dc).tolist(), l2win=l2win, colwin=colwin, attrib=attrib,
             PASS=bool((l2win or colwin) and attrib), time=time.strftime("%F %T"))
    json.dump(R, open(jp, "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k != "seeds"}), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("seed", nargs="?", type=int); ap.add_argument("split", nargs="?")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.cmd == "oof":
        cmd_oof(a.seed)
    elif a.cmd == "occ":
        assert a.split in ("train", "val")
        cmd_occ(a.seed, a.split)
    elif a.cmd == "screen":
        cmd_screen()
    elif a.cmd == "judge":
        cmd_judge()
    else:
        raise SystemExit(a.cmd)


if __name__ == "__main__":
    main()
