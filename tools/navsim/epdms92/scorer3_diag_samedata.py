# 신규(2026-11-30): 3 단계 사후 진단(관문 판정에 안 씀) — nn3 구조를 heads_x 와 **같은 학습 창(5000–35000)** 으로 학습해 tune ext 에서 token 안 쌍 AUROC 비교.
"""G1 의 nn3 는 바깥 겹 학습 행(≈ 18k token)으로만 학습돼 heads_x(27k 창)보다 자료가 적다. 자료 크기 차를 없앤 비교.
학습 창 덤프에는 예측 지도·자차 사슬 정보가 없어서 학습·평가 모두 지도 토큰 가림, mapfeat 0, 자차·직전 열 0 으로 맞춘다(구조 = 후보 자기 어텐션 + 다중 목표만).
사용: python tools/navsim/epdms92/scorer3_diag_samedata.py --seed 0 --out results/navsim_epdms92_stage3_20261130/diag_samedata
"""
import argparse
import glob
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
from common92 import SL, TS  # noqa: E402
import scorer3 as N3  # noqa: E402


def neutral(d):
    n = len(d["tokens"])
    d = dict(d)
    d["mf"] = np.zeros((n, 16, 11)); d["ego"] = np.zeros((n, 7)); d["prev"] = -np.ones(n, int)
    if "cmd" not in d:
        d["cmd"] = np.ones(n, int)
    return d, (np.zeros((n, 64, 40), np.float32), np.zeros((n, 64), np.float32), -np.ones((n, 64), np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(min(a.threads, 6))
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    dirs = sorted(glob.glob(os.path.join(TS.HEADS[a.seed], "train_*[0-9]")))
    tr = SL.C.concat([SL.C.load_dir(x) for x in dirs])
    pz = [np.load(os.path.join(x, "modes.npz")) for x in dirs]
    tr["poses"] = np.concatenate([z["poses16"] for z in pz]).astype(np.float64)
    tr["cmd"] = np.concatenate([z["cmd"] for z in pz])
    trn, trm = neutral(tr)
    ec_model, _ = K.ec_model_lam()
    d, EC, risk, p, pen, rule = S2.load("cur", a.seed, "tune", ec_model)
    if set(d["tokens"]) & set(tr["tokens"]):
        raise RuntimeError("학습 창과 tune 이 겹친다")
    ten, tem = neutral(d)
    Xtr, Ytr = N3.build_inputs(trn, trm), N3.targets(trn)
    Xte, Yte = N3.build_inputs(ten, tem), N3.targets(ten)
    print(f"[s{a.seed}] 학습 {len(Ytr)} 창(덤프 {dirs}), 평가 tune {len(Yte)} ({time.time() - t0:.0f}s)", flush=True)
    m = N3.fit(Xtr, Ytr, np.arange(len(Ytr)), log=lambda s: print(s, flush=True))
    P = N3.predict(m, Xte, np.arange(len(Yte)))
    valid = ~d["veto"]
    rep = dict(seed=a.seed, n_train=len(Ytr), n_eval=len(Yte), note="사후 진단 — 관문 판정에 안 씀")
    for h, jn, jh in (("nc", 0, 0), ("dac", 1, 1), ("ttc", 4, 2)):
        y = Yte[..., jn]
        rep[h] = dict(nn_samedata=N3.pair_auc(y, P[..., jn], valid)[0], heads_x=N3.pair_auc(y, p[..., jh], valid)[0])
        rep[h]["delta"] = rep[h]["nn_samedata"] - rep[h]["heads_x"]
        print(f"[s{a.seed}] {h} {rep[h]}", flush=True)
    json.dump(rep, open(os.path.join(a.out, f"samedata_s{a.seed}.json"), "w"), indent=1)
    print("SAMEDATA_DONE", flush=True)


if __name__ == "__main__":
    main()
