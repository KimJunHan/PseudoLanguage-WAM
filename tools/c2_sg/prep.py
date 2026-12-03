# 신규(2026-12-03): C2-SG 자료 준비 — 배포 MCMC SFT EMA 학생(시드 s) train 전수 기록 → 고정 배열(CPU, 재추론 없음, val 미사용).
"""입력: results/nusc_teacher_rerank_20261201/dump_s{s}_train/dump.pt (학생 검출 앵커·운동·16 후보·GT 미래 상자)
        results/nusc_teacher_rerank_20261201/prep_s{s}_train.npz (후보별 L2·충돌·배포 splat P·교사 행)
        data/infos/nuscenes_infos_train.pkl (현재 GT 상자, valid_flag)
산출: results/c2_sg_20261203/data_s{s}.npz
  split 0 = fit-train(525 장면 중 473), 1 = fit-tune(52 장면, 가중치 선택 전용), 2 = held(175 장면, 판정)
  anc (N,A,11) conf (N,A) mcls (N,A,6) mreg (N,A,6,6,2) amask (N,A) — 학생 검출(conf 내림차순, A = 48)
  occ (N,4,64,64) uint8 — GT 점유 t = 0, 1, 2, 3 s (렌더 tools/c2_sg/splat.py)
  reg (N,16,6,2) base (N,16) = logσ(cls) + λ log(1 − PS) (배포 디코더 점수) L2 (N,16,6) COL (N,16,6) gt (N,6,2) X0 (N,16,33) ev trow scene tokens
사용: CUDA_VISIBLE_DEVICES="" python tools/c2_sg/prep.py --seed s
"""
import argparse
import os
import pickle
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
RW = "results/nusc_teacher_rerank_20261201"
OUT = "results/c2_sg_20261203"
A = 384   # 수정(16:1x): 48 은 표본 절반, 128 도 6.4 % 표본에서 conf ≥ 0.15 검출을 잘랐다 → 기록 최대(381) 이상 = 자르지 않음
TUNE_FRAC, TUNE_SEED = 0.10, 20261203


def splits(tokens, scene):
    held = set(i["token"] for i in pickle.load(open("results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl", "rb"))["infos"])
    fit = set(i["token"] for i in pickle.load(open("results/nusc_trainsub/stride4/nuscenes_infos_train_excl_s4.pkl", "rb"))["infos"])
    sp = np.full(len(tokens), -1)
    for i, t in enumerate(tokens):
        sp[i] = 2 if t in held else (0 if t in fit else -1)
    if (sp < 0).any():
        raise RuntimeError(f"분할 밖 표본 {(sp < 0).sum()}")
    fs = np.array(sorted(set(scene[sp == 0])))
    tune = set(np.random.default_rng(TUNE_SEED).choice(fs, int(round(TUNE_FRAC * len(fs))), replace=False))
    sp[(sp == 0) & np.isin(scene, list(tune))] = 1
    return sp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
    import torch
    torch.set_num_threads(8)
    from tools.c2_sg.splat import boxes_occ
    os.chdir(ROOT)
    z = np.load(f"{RW}/prep_s{a.seed}_train.npz")
    d = torch.load(f"{RW}/dump_s{a.seed}_train/dump.pt", map_location="cpu", weights_only=False)["samples"]
    infos = pickle.load(open("data/infos/nuscenes_infos_train.pkl", "rb"))["infos"]
    N = len(d)
    tok = np.array([x["token"] for x in d])
    if not (tok == z["tokens"]).all():
        raise RuntimeError("dump 와 prep 표본 순서 불일치")
    scene = z["scene"]
    sp = splits(tok, scene)
    anc = np.zeros((N, A, 11), np.float32); conf = np.zeros((N, A), np.float32); mcls = np.zeros((N, A, 6), np.float32)
    mreg = np.zeros((N, A, 6, 6, 2), np.float16); am = np.zeros((N, A), bool)
    nmax = 0
    for i, x in enumerate(d):
        c = x["conf"].numpy(); o = np.argsort(-c, kind="stable")[:A]; m = len(o); nmax = max(nmax, len(c))
        anc[i, :m] = x["anchors"].numpy()[o]; conf[i, :m] = c[o]; mcls[i, :m] = x["mcls"].numpy()[o]
        mreg[i, :m] = x["mreg"].numpy()[o]; am[i, :m] = True
    occ = np.zeros((N, 4, 64, 64), np.uint8)
    B = 256
    for b0 in range(0, N, B):
        idx = range(b0, min(N, b0 + B))
        cur = []
        for i in idx:
            info = infos[d[i]["idx"]]
            assert info["token"] == tok[i]
            cur.append(np.asarray(info["gt_boxes"], np.float32)[np.asarray(info["valid_flag"], bool)])
        chans = [boxes_occ(cur)]
        for t in (1, 3, 5):                              # 1/2/3 s (2 Hz 색인)
            fb = [(d[i]["fut"][t] if (d[i]["fut"] is not None and len(d[i]["fut"]) > t) else np.zeros((0, 7), np.float32)) for i in idx]
            chans.append(boxes_occ(fb))
        occ[b0:b0 + len(idx)] = (torch.cat(chans, 1).clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        if b0 % 5120 == 0:
            print(f"[prep s{a.seed}] {b0}/{N}", flush=True)
    base = (torch.nn.functional.logsigmoid(torch.as_tensor(z["cls"])) + float(z["lam"]) * torch.log((1 - torch.as_tensor(z["PS"])).clamp_min(1e-6))).numpy()
    agree = float((base.argmax(1) == z["sel_dep"]).mean())
    if agree < 0.999:
        raise RuntimeError(f"배포 점수 재현 실패 {agree}")
    gt = np.stack([np.asarray(x["gt"], np.float32) for x in d])
    reg = np.stack([x["reg"].numpy() for x in d]).astype(np.float32)
    np.savez(f"{OUT}/data_s{a.seed}.npz", tokens=tok, scene=scene, split=sp, ev=z["ev"], trow=z["trow"], anc=anc, conf=conf, mcls=mcls,
             mreg=mreg, amask=am, occ=occ, reg=reg, base=base.astype(np.float32), L2=z["L2"], COL=z["COL"], gt=gt, X0=z["X0"],
             sel_dep=z["sel_dep"])
    print(f"[prep s{a.seed}] 끝 N={N} 분할 {np.bincount(sp)} ev {int(z['ev'].sum())} 앵커 최대 {nmax}(A={A}) 배포 점수 일치 {agree:.4f}", flush=True)


if __name__ == "__main__":
    main()
