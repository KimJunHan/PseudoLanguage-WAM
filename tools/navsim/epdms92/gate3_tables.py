# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 3 단계 — nn3 교차 적합 표 만들기 + 관문 G1(token 안 쌍 AUROC). navtrain tune ext 만, held·navtest 안 읽음.
"""시드 하나: stage2_lib.load("cur", s, "tune") → 바깥 겹 k ∈ {0,1} 마다 scorer3.nn_table(학습 = fold ≠ k, 시험 = fold == k) →
<out>/nn_s{s}_k{k}.npz(P (n,16,6), tokens). G1: 시험 겹 예측을 모은 바깥 OOF 로 NC·DAC·TTC(+DDC·TLC 참고) token 안 쌍 AUROC,
같은 행에서 heads_x(현재 안전 헤드) 위험과 비교 → <out>/g1_s{s}.json.
사용: OMP_NUM_THREADS=5 python tools/navsim/epdms92/gate3_tables.py --seed 0 --out results/navsim_epdms92_stage3_20261130/tables [--smoke 20]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common92 as K  # noqa: E402
import stage2_lib as S2  # noqa: E402
from common92 import SL  # noqa: E402
import scorer3 as N3  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--smoke", type=int, default=0, help="코드 경로 시험: 로그 앞 N 개, 에폭 1(결과는 판정에 안 씀)")
    a = ap.parse_args()
    if a.threads > 6:
        raise SystemExit("스레드 ≤ 6(시드 3 개 동시 ≤ 18)")
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    lg = lambda s: print(f"[s{a.seed} {time.time() - t0:.0f}s] {s}", flush=True)
    if a.smoke:
        N3.HP["epochs"] = 1
    ec_model, _ = K.ec_model_lam()
    d, EC, risk, p, pen, rule = S2.load("cur", a.seed, "tune", ec_model, smoke=a.smoke)
    X = N3.build_inputs(d, N3.load_map_raw(a.seed, d["tokens"]))
    Y = N3.targets(d)
    for k, v in X.items():
        if v.dtype != bool and not np.isfinite(v).all():
            raise RuntimeError(f"입력 {k} 비유한")
    lg(f"token {len(Y)} 입력 {[(k, v.shape) for k, v in X.items()]}")
    fold = np.array([SL.fold_of(x, 2) for x in d["log"]])
    oof = np.full(Y.shape, np.nan)
    for k in range(2):
        f = os.path.join(a.out, f"nn_s{a.seed}_k{k}.npz")
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        if os.path.exists(f) and not a.smoke:
            z = np.load(f); assert np.array_equal(z["tokens"], d["tokens"]); P = z["P"]
        else:
            P = N3.nn_table(X, Y, tr, te, d["log"], log=lg)
            assert np.isfinite(P).all()
            np.savez(f, P=P, tokens=d["tokens"], fold=fold, k=k, hp=json.dumps(N3.HP))
        oof[te] = P[te]
        lg(f"바깥 겹 {k} 끝")
    valid = ~d["veto"]
    rep = dict(seed=a.seed, n_tokens=len(Y), hp=N3.HP, smoke=a.smoke)
    # heads_x p 열: (nc, dac, ttc)
    for h, jn, jh in (("nc", 0, 0), ("dac", 1, 1), ("ttc", 4, 2), ("ddc", 2, None), ("tlc", 3, None)):
        y = Y[..., jn]
        an, npair, nt = N3.pair_auc(y, oof[..., jn], valid)
        r = dict(nn=an, pairs=npair, mixed_tokens=nt, pos_rate=float(y[valid].mean()),
                 nn_global=float(SL.C.auc(y[valid], oof[..., jn][valid])))
        if jh is not None:
            r["heads_x"] = N3.pair_auc(y, p[..., jh], valid)[0]
            r["heads_x_global"] = float(SL.C.auc(y[valid], p[..., jh][valid]))
            r["delta"] = r["nn"] - r["heads_x"]
        rep[h] = r
        lg(f"G1 {h}: {r}")
    # EP 회귀 참고: token 안 스피어만 평균(비거부)
    from scipy.stats import spearmanr
    rho = []
    for i in range(len(Y)):
        v = valid[i]
        if v.sum() >= 3 and np.ptp(Y[i, v, 5]) > 0:
            rho.append(spearmanr(oof[i, v, 5], Y[i, v, 5]).correlation)
    rep["ep_within_spearman"] = float(np.nanmean(rho)); rep["ep_within_n"] = len(rho)
    rho_raw = []
    for i in range(len(Y)):
        v = valid[i]
        if v.sum() >= 3 and np.ptp(Y[i, v, 5]) > 0:
            rho_raw.append(spearmanr(d["raw"][i, v], Y[i, v, 5]).correlation)
    rep["ep_within_spearman_rawlogit"] = float(np.nanmean(rho_raw))
    rep["seconds"] = time.time() - t0
    json.dump(rep, open(os.path.join(a.out, f"g1_s{a.seed}{'_smoke' if a.smoke else ''}.json"), "w"), indent=1, ensure_ascii=False)
    lg("GATE3_TABLES_DONE")


if __name__ == "__main__":
    main()
