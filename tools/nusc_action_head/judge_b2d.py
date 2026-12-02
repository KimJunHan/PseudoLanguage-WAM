# 신규(2026-12-02): 행동 토큰 주행 머리 v2 — B2D val 개방 루프 1 회 판정. 사전 등록 docs/b2d_action_head_20261202.md (v2 설계 docs/action_head_v2_20261202.md §5).
"""head_v2.cmd_judge_nusc 의 B2D 판(같은 군·지표 구성·부트스트랩), 차이:
  - 평가 표본 = 교사 색인 val 2 Hz 키프레임 중 미래 6 점 완비(ev). 부트스트랩 단위 = 경로 clip.
  - L2 = B2D 평가기(models/head/sparse_head.py compute_planner_metric_stp3) 와 같은 정의: plan_L2_{j}s = 앞 2j 점 평균 L2, avg = 세 값 평균
    (common.traj_metrics horizons (2,4,6) 와 같은 식). 충돌 = 같은 PlanningMetric(ST-P3) obj_box_col, 정답 궤적도 충돌하는 시점 제외(prep_b2d.stp3_col).
  - '시드' = 머리 초기화 시드 0/1/2 (학생 = 배포 GRPO full_s0 EMA 하나; act_s1/s2 → act_s0 링크). 문서에 결과 전 기록.
  - 비교(보고만): B = 배포 GRPO 계획 plan_temp_2hz(= 앵커), SFT = MCMC SFT s0 EMA 의 같은 표본 계획(results.pkl), 각자 모델 기록 지표와 재계산 일치 단언.
채택(ADOPT) = 평균 ΔL2avg(G−S) ≤ −0.005 이고 세 시드 < 0, (G−O) 도 같음, 경로 clip 부트스트랩 10,000 회 99.17 백분위 상한 ΔL2(G−S), ΔL2(G−O) < 0.
보고만: 충돌·토큰 정확도·v1 엄격 규칙(C1∧C2∧C3, Δcol(G−O) ≤ +0.02 %p)·계획 대비·토큰만 복호·정답 토큰 바닥.
사용: CUDA_VISIBLE_DEVICES="" python tools/nusc_action_head/judge_b2d.py [--workers 16]   (judge.json 이 있으면 거부, prereg.sha256 확인)
"""
import argparse
import functools
import hashlib
import json
import os
import pickle  # 신뢰 자료: 저장소 자체 평가 산출 results.pkl
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from common import SPECS, Codebook, step_weights, tok_acc, traj_metrics  # noqa: E402
import v2  # noqa: E402
from prep_b2d import horizon_col, stp3_col  # noqa: E402

SPEC = SPECS["b2d"]
W = os.environ.get("JUDGE_W_TEST", os.path.join(ROOT, "results/b2d_action_head_20261202"))   # JUDGE_W_TEST = 시험 전용(train 스모크를 val 자리에)
NO_SFT = os.environ.get("JUDGE_NO_SFT_TEST") == "1"                                                # 시험 전용(train 스모크는 SFT val 기록과 대조 불가)
DOC = os.path.join(ROOT, "docs/b2d_action_head_20261202.md")
SFT = os.path.join(ROOT, "evaluation/hipad_b2d_laq_v2_teacher_stage3_sft_mcmc_s0_ema_det/results.pkl")
TH_DL2, TH_DACC, TH_DCOL = -0.005, 0.005, 0.0002
PCT = 100 - 100 * 0.025 / 3
NBOOT = 10000


def log(m):
    print(m, flush=True)


def _job(arg):
    import torch
    torch.set_num_threads(1)
    return stp3_col(*arg)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jp = os.path.join(W, "judge.json")
    if os.path.exists(jp):
        raise SystemExit("judge.json 이 이미 있다 — val 판정은 1 회")
    want = open(os.path.join(W, "prereg.sha256")).read().split()[0]
    for f in (os.path.join(W, "prereg_copy.md"), DOC):
        if hashlib.sha256(open(f, "rb").read()).hexdigest() != want:
            raise SystemExit(f"사전 등록 해시 불일치: {f}")
    for s in range(3):
        for arm in "GSO":
            if not os.path.exists(os.path.join(W, f"final_s{s}_{arm}.npz")):
                raise SystemExit(f"final_s{s}_{arm} 없음")
    t0 = time.time()
    cb = Codebook(SPEC["codebook"], SPEC["K"]); hz = SPEC["horizons"]; wt = step_weights(SPEC["T"], hz)
    z0 = dict(np.load(os.path.join(W, "act_s0_val.npz")))
    ev = z0["ev"]; scene = z0["scene"][ev]; gt = z0["gt"][ev].astype(np.float64); gtok = z0["gt_tok"][ev]
    trajs, tokp = {}, {}
    for s in range(3):
        if os.path.realpath(os.path.join(W, f"act_s{s}_val.npz")) != os.path.realpath(os.path.join(W, "act_s0_val.npz")):
            raise RuntimeError("B2D 시드 = 머리 초기화 시드 — act_s{s} 는 act_s0 링크여야 한다")
        trajs[f"B{s}"] = z0["plan_anchor"][ev]
        for arm in "GSO":
            f = np.load(os.path.join(W, f"final_s{s}_{arm}.npz"))
            if not np.array_equal(f["tokens_val"], z0["tokens"]):
                raise RuntimeError("final token 순서 불일치")
            tokp[f"{arm}{s}"] = f["pred_val"][ev]
            trajs[f"{arm}{s}"] = v2.decode_v2(cb.book, f["pred_val"][ev], f["rho_val"][ev])
            trajs[f"{arm}{s}_tokonly"] = v2.decode_v2(cb.book, f["pred_val"][ev])
    tea = np.load(os.path.join(W, "teacher_act.npz"))
    em = tea["emitted"][z0["trow"][ev]]; has_em = (em >= 0).all(1)
    trajs["GTtok_v2"] = v2.decode_v2(cb.book, gtok, z0["rho"][ev]); trajs["GTtok_fs"] = v2.decode_v2(cb.book, gtok)
    import torch
    _tl = torch.load
    torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
    try:
        sft = None if NO_SFT else pickle.load(open(SFT, "rb"))
    finally:
        torch.load = _tl
    di = z0["didx"][ev]
    if sft is not None:     # 같은 test config·같은 데이터셋 순서의 SFT 평가 기록(색인 = 데이터셋 색인 didx). 재계산 지표 대조로 표본 정합 확인
        trajs["SFT"] = np.stack([np.asarray(sft[i]["img_bbox"]["plan_temp_2hz"], np.float32) for i in di])
        sft_l2 = np.array([[sft[i]["metric_results"][f"plan_L2_{k}s"] for k in (1, 2, 3)] for i in di])
        sft_col = np.array([[sft[i]["metric_results"][f"plan_obj_box_col_{k}s"] for k in (1, 2, 3)] for i in di])
    else:
        trajs["SFT"] = trajs["B0"]; sft_l2 = z0["met_L2"][ev]; sft_col = z0["met_col"][ev]
    names = list(trajs)
    off, boxes, attr = z0["box_off"], z0["boxes"], z0["attr"]
    rows_ev = np.where(ev)[0]
    jobs = [(np.stack([trajs[k][j] for k in names]), gt[j], boxes[off[i]:off[i + 1]], attr[off[i]:off[i + 1]]) for j, i in enumerate(rows_ev)]
    with get_context("fork").Pool(a.workers) as pool:
        Cc = np.stack(pool.map(_job, jobs, chunksize=8))            # (n_ev, n_names, 6)
    col = {k: Cc[:, j] for j, k in enumerate(names)}
    # 재현 단언: 배포 계획·SFT 계획의 재계산 지표 = 각 모델 평가 기록
    if not np.allclose(horizon_col(col["B0"]), z0["met_col"][ev], rtol=0, atol=1e-7) or not np.allclose(horizon_col(col["SFT"]), sft_col, rtol=0, atol=1e-7):
        raise RuntimeError("충돌 재계산이 평가 기록과 다르다")
    e = lambda tr: np.stack([np.sqrt(((tr - gt) ** 2).sum(-1))[:, :2 * k].mean(1) for k in (1, 2, 3)], 1)
    if np.abs(e(trajs["B0"]) - z0["met_L2"][ev]).max() > 1e-4 or np.abs(e(trajs["SFT"]) - sft_l2).max() > 1e-4:
        raise RuntimeError("L2 재계산이 평가 기록과 다르다")
    R = dict(n_eval=int(ev.sum()), n_routes=int(len(np.unique(scene))), teacher_emitted_complete=float(has_em.mean()), arms={}); per = {}
    for name, tr in trajs.items():
        l2, l2s = traj_metrics(tr, gt, hz); c = col[name].astype(np.float64)
        cs = [float(c.mean(0)[:h].mean()) for h in hz]; r = dict(L2=l2, col=cs + [float(np.mean(cs))])
        if name in tokp:
            ac, _ = tok_acc(tokp[name], gtok); r.update(acc_step=ac.tolist(), acc=float(ac.mean()))
            cons, _ = traj_metrics(tr, trajs[f"B{name[1]}"], hz); r["consist_L2_vs_plan"] = cons[-1]
        per[name + "_l2"] = l2s; per[name + "_col"] = (c * wt).sum(1); R["arms"][name] = r
    if has_em.any():   # 진단: 교사 자신의 Action 줄(v2 복호, 보정 없음)
        l2, _ = traj_metrics(v2.decode_v2(cb.book, em[has_em]), gt[has_em], hz); R["teacher_action_line_tokonly_L2_on_emitted"] = l2
    g = lambda a_, k: np.array([R["arms"][f"{a_}{s}"][k][-1] if isinstance(R["arms"][f"{a_}{s}"][k], list) else R["arms"][f"{a_}{s}"][k] for s in range(3)])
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
    c1 = bool(dS.mean() <= TH_DL2 and (dS < 0).all() and dO.mean() <= TH_DL2 and (dO < 0).all())
    c2 = bool(aS.mean() >= TH_DACC and (aS > 0).all() and aO.mean() >= TH_DACC and (aO > 0).all())
    c3 = bool(P["L2_GS"]["upper"] < 0 and P["L2_GO"]["upper"] < 0 and P["col_GO"]["upper"] <= TH_DCOL)
    R.update(dL2_G_S=dS.tolist(), dL2_G_O=dO.tolist(), dacc_G_S=aS.tolist(), dacc_G_O=aO.tolist(), dcol_G_O=cO.tolist(),
             report_dL2_G_vs_plan=dB.tolist(), report_dcol_G_vs_plan=cB.tolist(), boot=P, ADOPT=adopt,
             strict_v1_rule=dict(C1=c1, C2=c2, C3=c3, PASS=bool(c1 and c2 and c3)),
             rule="docs/b2d_action_head_20261202.md: 채택 = 평균 ΔL2avg(G−S),(G−O) ≤ −0.005 · 세 시드 < 0 · 경로 clip 부트스트랩 99.17 % 상한 < 0. "
                  "충돌·정확도·엄격 규칙·계획(GRPO B, SFT) 대비는 보고만. 시드 = 머리 초기화 시드(학생 full_s0 하나)",
             time=time.strftime("%F %T"), sec=time.time() - t0)
    json.dump(R, open(jp, "w"), indent=1)
    m = lambda a_, k: float(np.mean(g(a_, k)))
    log(f"L2 G {m('G','L2'):.4f} S {m('S','L2'):.4f} O {m('O','L2'):.4f} 계획(GRPO) {m('B','L2'):.4f} SFT {R['arms']['SFT']['L2'][-1]:.4f} | "
        f"col% G {100*m('G','col'):.4f} O {100*m('O','col'):.4f} 계획 {100*m('B','col'):.4f} | acc G {m('G','acc'):.4f} | "
        f"ΔL2 G−S {dS.round(4)} G−O {dO.round(4)} | boot {json.dumps(P)} → ADOPT {adopt} (엄격 {c1 and c2 and c3})")


if __name__ == "__main__":
    main()
