# 신규(2026-12-02): 행동 토큰 주행 머리 v2 — NAVSIM 1 회 판정(navtest·navhard). 사전 등록 docs/navsim_action_head_20261202.md.
"""단계
  preds : final_s{s}_{G,S,O}.npz 의 예측 토큰·보정 → v2 복호(교사 프레임) → 자차 (x = y_t, y = −x_t, heading = 누적 Δθ) (8,3) float32
          → results/navsim_action_head_20261202/epdms/{split}_s{s}_{arm}/navsim_pred.pkl  (+ 정답 토큰 v2 복호 'GTtok' 는 만들지 않음: 정답 미래가 필요 없는 공식 채점에 쓸 이유 없음)
  score : 공식 devkit 채점 — navtest = tools/navsim/run_navsim_eval_cpu8.sh, navhard = scripts/navsim/run_navhard_eval_cpu8.sh (91.08/36.03 과 같은 스크립트)
  judge : judge.json (이미 있으면 거부). 채택 = 사전 등록 §5 (navtest).
"""
import glob
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from common import SPECS, Codebook, tok_acc, traj_metrics  # noqa: E402
import v2  # noqa: E402

W = os.path.join(ROOT, "results/navsim_action_head_20261202")
E = os.path.join(W, "epdms")
SPEC = SPECS["navsim"]
TH = 0.3                       # 평균 ΔEPDMS(G−S),(G−O) 하한(점)
PCT = 100 - 100 * 0.025 / 3
NBOOT = 10000
REF = {"navtest": 91.08, "navhard": 36.03}     # 현재 최종(보고용 비교)


def decode_ego(toks, rho):
    cb = Codebook(SPEC["codebook"], SPEC["K"])
    p = v2.decode_v2(cb.book, toks, rho)                         # 교사 프레임
    th = np.cumsum(cb.book[toks, 2], 1)                            # 누적 Δθ (교사·자차 회전은 같은 방향 회전이라 heading 그대로)
    return np.concatenate([np.stack([p[..., 1], -p[..., 0]], -1), th[..., None]], -1).astype(np.float32)


def cmd_preds():
    for sp in ("navtest", "navhard"):
        for s in range(3):
            for arm in "GSO":
                d = os.path.join(E, f"{sp}_s{s}_{arm}"); os.makedirs(d, exist_ok=True)
                pp = os.path.join(d, "navsim_pred.pkl")
                if os.path.exists(pp):
                    continue
                f = np.load(os.path.join(W, f"final_s{s}_{arm}.npz"))
                tr = decode_ego(f[f"pred_{sp}"], f[f"rho_{sp}"])
                if not np.isfinite(tr).all():
                    raise RuntimeError(f"{sp} s{s} {arm}: 비유한 궤적")
                pickle.dump({str(t): tr[i] for i, t in enumerate(f[f"tokens_{sp}"])}, open(pp, "wb"))
                print(f"[pred] {pp} {len(tr)}", flush=True)


def cmd_score(par=6):
    jobs = []
    for sp in ("navtest", "navhard"):
        for s in range(3):
            for arm in "GSO":
                d = os.path.join(E, f"{sp}_s{s}_{arm}")
                done = glob.glob(os.path.join(d, "epdms", "*.csv")) if sp == "navtest" else glob.glob(os.path.join(d, "epdms", "navhard_epdms.txt"))
                if done:
                    continue
                sh = "tools/navsim/run_navsim_eval_cpu8.sh" if sp == "navtest" else "scripts/navsim/run_navhard_eval_cpu8.sh"
                jobs.append((d, ["bash", sh, os.path.join(d, "navsim_pred.pkl"), os.path.join(d, "epdms")]))
    run = []
    while jobs or run:
        while jobs and len(run) < par:
            d, cmd = jobs.pop(0)
            run.append((d, subprocess.Popen(cmd, cwd=ROOT, stdout=open(os.path.join(d, "score.log"), "w"), stderr=subprocess.STDOUT)))
        time.sleep(30)
        for d, p in list(run):
            if p.poll() is not None:
                run.remove((d, p))
                if p.returncode != 0:
                    raise RuntimeError(f"채점 실패 {d} (score.log)")
                print(f"[score] {d} 끝", flush=True)


def navtest_csv(d):
    import pandas as pd
    fs = sorted(glob.glob(os.path.join(d, "epdms", "*.csv")))
    if len(fs) != 1:
        raise RuntimeError(f"{d}: CSV {len(fs)}")
    df = pd.read_csv(fs[0]); avg = df[df["token"] == "average_all_frames"].iloc[0]
    return df[df["token"] != "average_all_frames"].set_index("token"), float(avg["score"]) * 100


def navhard_score(d):
    for ln in open(os.path.join(d, "epdms", "navhard_epdms.txt")):
        if ln.startswith("EPDMS navhard"):
            return float(ln.split("=")[1].split()[0]) * 100
    raise RuntimeError(f"{d}: navhard EPDMS 줄 없음")


def cmd_judge():
    jp = os.path.join(W, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 있음 — 1 회")
    R = dict(navtest={}, navhard={}, diag={}); per = {}
    for s in range(3):
        for arm in "GSO":
            df, sc = navtest_csv(os.path.join(E, f"navtest_s{s}_{arm}"))
            R["navtest"][f"{arm}{s}"] = sc; per[f"{arm}{s}"] = df["score"]
            R["navhard"][f"{arm}{s}"] = navhard_score(os.path.join(E, f"navhard_s{s}_{arm}"))
            f = np.load(os.path.join(W, f"final_s{s}_{arm}.npz"))
            for sp in ("navtest", "navhard"):            # 진단: 정답 미래 완비 token 의 토큰 정확도·복호 L2(교사 프레임)
                z = np.load(os.path.join(W, f"act_s{s}_{sp}.npz")); ev = z["ev"]
                cb = Codebook(SPEC["codebook"], SPEC["K"])
                l2, _ = traj_metrics(v2.decode_v2(cb.book, f[f"pred_{sp}"][ev], f[f"rho_{sp}"][ev]), z["gt"][ev], SPEC["horizons"])
                a, _ = tok_acc(f[f"pred_{sp}"][ev], z["gt_tok"][ev])
                R["diag"][f"{sp}_{arm}{s}"] = dict(L2=l2, acc=float(a.mean()), n=int(ev.sum()))
    g = lambda sp, a: np.array([R[sp][f"{a}{s}"] for s in range(3)])
    dS, dO = g("navtest", "G") - g("navtest", "S"), g("navtest", "G") - g("navtest", "O")
    hS, hO = g("navhard", "G") - g("navhard", "S"), g("navhard", "G") - g("navhard", "O")
    import pickle as pk  # 신뢰 자료(저장소 자체 infos)
    sys.path.insert(0, os.path.join(ROOT, "tools/navsim/headroom")); sys.path.insert(0, os.path.join(ROOT, "tools/navsim/epdms92"))
    import dump_eval_features_agent as DF
    infos, _ = DF.PN.load_pkl(os.path.join(ROOT, "data/infos/navsim_20261019/navsim_navtest.pkl"))
    lg = {i.get("navsim_token", i["token"]): i["log_name"] for i in infos}
    idx = per["G0"].index; logs = np.array([lg[t] for t in idx]); ul = np.unique(logs)
    rows = {l: np.where(logs == l)[0] for l in ul}; cnt = np.array([len(rows[l]) for l in ul])
    KK = np.random.default_rng(0).integers(0, len(ul), (NBOOT, len(ul))); P = {}
    for nm, a0 in (("GS", "S"), ("GO", "O")):
        dv = np.mean([per[f"G{s}"].loc[idx].to_numpy(float) - per[f"{a0}{s}"].loc[idx].to_numpy(float) for s in range(3)], 0) * 100
        sums = np.array([np.nansum(dv[rows[l]]) for l in ul]); bs = sums[KK].sum(1) / cnt[KK].sum(1)
        P[nm] = dict(mean=float(np.nanmean(dv)), lower=float(np.percentile(bs, 100 - PCT)), upper=float(np.percentile(bs, PCT)))
    adopt = bool(dS.mean() >= TH and (dS > 0).all() and dO.mean() >= TH and (dO > 0).all() and P["GS"]["lower"] > 0 and P["GO"]["lower"] > 0)
    R.update(dEPDMS_navtest_G_S=dS.tolist(), dEPDMS_navtest_G_O=dO.tolist(), dEPDMS_navhard_G_S=hS.tolist(), dEPDMS_navhard_G_O=hO.tolist(),
             boot_navtest=P, ADOPT=adopt, report_vs_current=dict(navtest_G=float(g("navtest", "G").mean()), navhard_G=float(g("navhard", "G").mean()), current=REF),
             rule="v2 §5 NAVSIM: 평균 ΔEPDMS(G−S),(G−O) ≥ +0.3 · 세 시드 > 0 · 로그 부트스트랩 99.17 % 하한 > 0 (navtest). navhard·현재 최종 대비는 보고",
             time=time.strftime("%F %T"))
    json.dump(R, open(jp, "w"), indent=1)
    print(f"navtest G {g('navtest','G').mean():.2f} S {g('navtest','S').mean():.2f} O {g('navtest','O').mean():.2f} (현재 91.08) | navhard G {g('navhard','G').mean():.2f} "
          f"S {g('navhard','S').mean():.2f} O {g('navhard','O').mean():.2f} (현재 36.03) | ΔG−S {dS.round(2)} ΔG−O {dO.round(2)} boot {json.dumps(P)} → ADOPT {adopt}", flush=True)


if __name__ == "__main__":
    {"preds": cmd_preds, "score": cmd_score, "judge": cmd_judge}[sys.argv[1]]()
