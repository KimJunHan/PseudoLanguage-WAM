# 신규(2026-12-01): 교사 토큰 재선택 머리(문서 §7.4) — 전수 기록(dump.pt) → 머리 학습·판정용 배열(CPU).
"""표본마다: 16 모드 시점별 L2·충돌(tools/eval_nusc_planning.py 와 같은 single_coll, GT 자차 충돌 시점 제외), 배포 splat rescore 의 P·선택,
§7.0(b) 학생 특징 X0, 계획 질의 feat16, 교사 토큰 행 번호, 평가 표본 표시(미래 GT 완비).
단언: 오프라인 배포 선택 궤적 = 기록 시 모델 출력 plan(≤ 1e-4) — 어긋나면 멈춤.
산출 results/nusc_teacher_rerank_20261201/prep_s{s}_{split}.npz
사용: CUDA_VISIBLE_DEVICES="" python tools/nusc_teacher_rerank/prep.py --seed s --split train|val [--workers 16]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
W = "results/nusc_teacher_rerank_20261201"
CONFIG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
_G = {}


def _coll(arg):
    import torch
    torch.set_num_threads(1)
    from tools.eval_nusc_planning import single_coll
    reg, gt, fut = arg
    reg = torch.as_tensor(reg); gt = torch.as_tensor(gt)
    gc = single_coll(gt.clone(), fut)
    return np.stack([(single_coll(reg[k].clone(), fut) & ~gc).numpy() for k in range(reg.shape[0])]).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dump", default=None, help="시험 전용: 다른 기록 경로"); ap.add_argument("--allow_smoke", action="store_true", help="시험 전용")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    from tools.select_splat_rescore import _setup
    t0 = time.time()
    d = torch.load(a.dump or os.path.join(W, f"dump_s{a.seed}_{a.split}", "dump.pt"), map_location="cpu", weights_only=False)
    if (d["smoke"] and not a.allow_smoke) or d["split"] != a.split:
        raise SystemExit("기록 메타 불일치")
    o = d["cfg_options"]
    mode = o["model.head.onedecoder_head.plan_decoder.rescore_mode"]
    if mode != "splat":
        raise SystemExit(f"배포 rescore {mode} — 이 도구는 splat 배포만")
    sv = float(o["model.head.onedecoder_head.plan_decoder.splat_sigma_v"]); lam = float(o["model.head.onedecoder_head.plan_decoder.splat_penalty"])
    cfg = _setup(CONFIG)
    pdcfg = dict(cfg.model.head.onedecoder_head.plan_decoder)
    pdcfg.update(rescore_mode="box", splat_sigma_v=None, splat_penalty=None)
    pd = build_from_cfg(pdcfg, BBOX_CODERS)
    S = d["samples"]; n = len(S)
    meta = np.load(os.path.join(W, "teacher", "meta.npz"))
    trow = {t: i for i, t in enumerate(meta["tokens"])}
    CLS = np.stack([s["cls"].numpy() for s in S]).astype(np.float32)
    REG = np.stack([s["reg"].numpy() for s in S]).astype(np.float32)            # (n, 16, 6, 2)
    F16 = np.stack([s["feat16"] for s in S])
    PS = np.zeros((n, 16), np.float32); SEL = np.zeros(n, np.int64); mism = 0
    with torch.no_grad():
        for k, s in enumerate(S):
            cls = s["cls"][None].float().clone(); reg = s["reg"][None].float()
            if s["conf"].numel():
                c, _ = pd.rescore_splat(cls, reg, s["mcls"][None], s["mreg"][None], s["anchors"][None], s["conf"][None], sigma_v=sv, penalty=lam)
                PS[k] = pd._splat_last_P[0].numpy(); SEL[k] = int(c[0].argmax())
            else:
                SEL[k] = int(s["cls"].argmax())
            mism += int(np.abs(REG[k, SEL[k]] - s["plan"][:6, :2]).max() > 1e-4)
    if mism:
        raise RuntimeError(f"오프라인 배포 선택이 모델 출력과 {mism} 표본에서 다르다")
    ev = np.array([s["fut"] is not None for s in S])
    L2 = np.full((n, 16, 6), np.nan, np.float32); COL = np.zeros((n, 16, 6), np.uint8)
    GT = np.stack([s["gt"] for s in S]).astype(np.float32)
    L2[ev] = np.sqrt(((REG[ev] - GT[ev][:, None]) ** 2).sum(-1))
    jobs = [(REG[k], GT[k], S[k]["fut"]) for k in np.where(ev)[0]]
    with get_context("fork").Pool(a.workers) as pool:
        res = pool.map(_coll, jobs, chunksize=32)
    COL[ev] = np.stack(res)
    # §7.0(b) 학생 특징 X0 (n, 16, 33)
    ar = np.arange(n); reg12 = REG.reshape(n, 16, 12)
    rank = np.argsort(np.argsort(-CLS, 1), 1); top = reg12[ar, CLS.argmax(1)]
    X0 = np.concatenate([reg12, reg12 - reg12.mean(1, keepdims=True), CLS[..., None], rank[..., None],
                         np.linalg.norm((reg12 - top[:, None]).reshape(n, 16, 6, 2), axis=-1), PS[..., None]], -1).astype(np.float32)
    toks = np.array([s["token"] for s in S]); scene = np.array([s["scene"] for s in S])
    TROW = np.array([trow[t] for t in toks])
    np.savez(a.out or os.path.join(W, f"prep_s{a.seed}_{a.split}.npz"), tokens=toks, scene=scene, trow=TROW, ev=ev, cls=CLS, reg=REG, feat16=F16,
             X0=X0, PS=PS, sel_dep=SEL, L2=L2, COL=COL, sv=sv, lam=lam)
    print(f"[완료] s{a.seed} {a.split}: 표본 {n}, 평가 {int(ev.sum())}, 배포 선택 재현 불일치 0, σ_v {sv} λ {lam}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
