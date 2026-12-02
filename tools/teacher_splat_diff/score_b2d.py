# 신규(2026-12-02): Teacher-Splatted Selective Diffusion L1 B2D train 선별 채점·판정(CPU, 사전 등록 §4.2 nuScenes·B2D 식).
#   지표 = 배포 선택 plan_temp_2hz 의 L2(누적 평균 1/2/3 s 의 평균) · ST-P3 상자 충돌(tools/nusc_action_head/prep_b2d.stp3_col — 모델 평가기와 같은 계산,
#   정답 궤적 충돌 시점 제외)의 같은 평균. 미래 GT 완비(gt_mask 6 칸 모두 1) 키프레임만. 3 '시드' = 추론 잡음 시드 0/1/2.
#   단언: 모든 군의 키프레임 token 순서 동일.
#   사용: CUDA_VISIBLE_DEVICES="" python tools/teacher_splat_diff/score_b2d.py --root results/teacher_splat_diff_20261202/b2d_train
import argparse
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)


def hz(v):
    c = [v[..., :j + 1].mean(-1) for j in range(6)]
    return (c[1] + c[3] + c[5]) / 3


def _col(arg):
    import torch
    torch.set_num_threads(1)
    from tools.nusc_action_head.prep_b2d import stp3_col
    plan, gt, boxes, attr = arg
    return stp3_col(plan[None], gt, boxes, attr)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--arms", nargs="+", default=["O", "T", "S", "Td", "Tr"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2]); ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    import torch
    per, res, ref = {}, {}, None
    for s in a.seeds:
        for arm in a.arms:
            p = os.path.join(a.root, f"{arm}_s{s}", "dump.pt")
            if not os.path.exists(p):
                print("없음", p); continue
            d = torch.load(p, map_location="cpu", weights_only=False); S = d["samples"]
            tok = [x["token"] for x in S]
            ref = ref or tok
            if tok != ref:
                raise RuntimeError(f"{arm} s{s} 순서 다름")
            ev = np.array([bool((np.asarray(x["gt_mask"]) > 0.5).all()) and x["boxes"] is not None for x in S])
            PL = np.stack([x["plan"][:6, :2] for x in S]); GT = np.stack([x["gt"][:6, :2] for x in S]).astype(np.float64).cumsum(1).astype(np.float32)   # gt_ego_fut_trajs_2hz = 시점별 증분(prep_b2d 와 같음)
            l2 = np.sqrt(((PL - GT) ** 2).sum(-1))
            jobs = [(PL[k], GT[k], S[k]["boxes"], S[k]["attr"]) for k in np.where(ev)[0]]
            with get_context("fork").Pool(a.workers) as pool:
                C = np.stack(pool.map(_col, jobs, chunksize=16)).astype(np.float64)
            per[(arm, s)] = dict(l2=hz(l2[ev]), col=hz(C), scenes=np.array([x["scene"] for x in S])[ev])
            res[f"{arm}_s{s}"] = dict(L2=float(per[(arm, s)]["l2"].mean()), col_pct=100 * float(per[(arm, s)]["col"].mean()), n_eval=int(ev.sum()),
                                      diag=d.get("diag_mean"))
            print(arm, s, res[f"{arm}_s{s}"], flush=True)
    gate = {}; rng = np.random.RandomState(0)
    for V in ("T", "Td", "Tr"):
        if not all((V, s) in per and ("O", s) in per and ("S", s) in per for s in a.seeds):
            continue
        dLO = [per[(V, s)]["l2"].mean() - per[("O", s)]["l2"].mean() for s in a.seeds]
        dLS = [per[(V, s)]["l2"].mean() - per[("S", s)]["l2"].mean() for s in a.seeds]
        dC = [100 * (per[(V, s)]["col"].mean() - per[("O", s)]["col"].mean()) for s in a.seeds]
        sc = per[(V, a.seeds[0])]["scenes"]; us = np.unique(sc); gi = [np.where(sc == u)[0] for u in us]
        dS = np.mean([per[(V, s)]["l2"] - per[("S", s)]["l2"] for s in a.seeds], 0)
        bs = [dS[np.concatenate([gi[k] for k in rng.randint(0, len(us), len(us))])].mean() for _ in range(10000)]
        g = dict(dL2_VO=dLO, dL2_VS=dLS, dcol_VO_pp=dC, mean_dL2_VO=float(np.mean(dLO)), mean_dL2_VS=float(np.mean(dLS)),
                 mean_dcol_VO_pp=float(np.mean(dC)), boot95_hi_VS=float(np.percentile(bs, 95)))
        g["S1_effect"] = bool(g["mean_dL2_VO"] <= -0.005 and all(x < 0 for x in dLO))
        g["S2_attrib"] = bool(g["mean_dL2_VS"] < 0 and all(x < 0 for x in dLS) and g["boot95_hi_VS"] < 0)
        g["S3_col"] = bool(g["mean_dcol_VO_pp"] <= 0.02)
        g["PASS"] = bool(g["S1_effect"] and g["S2_attrib"] and g["S3_col"]) if V != "Tr" else None
        gate[V] = g
        print(V, json.dumps(g, default=float), flush=True)
    json.dump(dict(per_run=res, gate=gate, note="B2D train 키프레임 흐름 클립 stride 16 선별, 시드 = 추론 잡음 시드. 사전 등록 §4.2."),
              open(os.path.join(a.root, "screen.json"), "w"), indent=1, default=float, ensure_ascii=False)


if __name__ == "__main__":
    main()
