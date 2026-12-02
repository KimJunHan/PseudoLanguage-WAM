# 신규(2026-12-02): Teacher-Splatted Selective Diffusion L1 nuScenes train 선별 채점·판정(CPU). 사전 등록 docs/teacher_splatted_diffusion_20261202.md §4.
#   지표 = tools/eval_nusc_planning.py 식(누적 평균 1s/2s/3s 의 평균, 충돌 = single_coll & ~GT 자차 충돌), 미래 GT 완비 표본.
#   대상 = 배포 디코더 출력 plan_temp_2hz(splat 재채점 선택). 진단: 16 모드 최소 L2(oracle16), 교사 장 재채점 R(§3.3, 판정 밖).
#   단언: (1) O 군 부분집합 첫 장면 cls·reg = 전수 기록 dump_s{s}_train(≤1e-4)  (2) 모든 군의 표본 token 순서 동일.
#   사용: CUDA_VISIBLE_DEVICES="" python tools/teacher_splat_diff/score_nusc.py [--arms O T S Td Tr] [--seeds 0 1 2]
import argparse
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
W = "results/teacher_splat_diff_20261202"
FULL = "results/nusc_teacher_rerank_20261201/dump_s{}_train/dump.pt"


def _coll(arg):
    import torch
    torch.set_num_threads(1)
    from tools.eval_nusc_planning import single_coll
    trajs, gt, fut = arg
    gc = single_coll(torch.as_tensor(gt).clone(), fut)
    return np.stack([(single_coll(torch.as_tensor(t).clone(), fut) & ~gc).numpy() for t in trajs]).astype(np.uint8)


def hz(v):
    c = [v[..., :j + 1].mean(-1) for j in range(6)]
    return (c[1] + c[3] + c[5]) / 3


def teacher_rescore(S, fld, sv, lam):
    """§3.3 R: 배포 splat 재채점의 학생 검출·운동을 교사 물체 Gaussian 으로 바꿔(등속 1 모드, 확신도 = 교사 conf) 다시 고른다. 반환 sel (n,)."""
    import torch
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    from tools.select_splat_rescore import _setup
    cfg = _setup("configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py")
    pdcfg = dict(cfg.model.head.onedecoder_head.plan_decoder); pdcfg.update(rescore_mode="splat", splat_sigma_v=sv, splat_penalty=lam)
    pd = build_from_cfg(pdcfg, BBOX_CODERS)
    from tools.nusc_ggs_rerank import ggs_field as GF
    g = np.load(GF.GEOM); pos = {t: i for i, t in enumerate(g["tokens"])}
    sel = np.zeros(len(S), np.int64)
    tau = np.arange(1, 7) * 0.5
    for k, s in enumerate(S):
        r = pos[s["token"]]; v = g["obj_valid"][r]
        if not v.any():
            sel[k] = int(s["cls"].argmax()); continue
        o = g["obj"][r][v].astype(np.float64); xy = g["obj_xy_cal"][r][v].astype(np.float64)
        vel = np.nan_to_num(g["obj_vel_text"][r][v].astype(np.float64)); cf = g["obj_conf"][r][v].astype(np.float64)
        L, Wd = np.maximum(o[:, 2], 0.1), np.maximum(o[:, 3], 0.1); hx, hy = o[:, 4], o[:, 5]
        ok = (np.abs(hx) + np.abs(hy)) > 0.5
        L2_, W2_ = np.where(ok, L, np.maximum(L, Wd)), np.where(ok, Wd, np.maximum(L, Wd))
        A = np.zeros((len(o), 11)); A[:, :2] = xy
        # plan_decoder: dims = anchors[..., [W, L]].exp() → box_cov(length = dims[0], width = dims[1]); W = 3, L = 4 색인
        A[:, 3] = np.log(L2_); A[:, 4] = np.log(W2_); A[:, 6] = np.where(ok, hy, 0.0); A[:, 7] = np.where(ok, hx, 1.0); A[:, 8:10] = vel
        mreg = vel[:, None, None, :] * tau[None, None, :, None]                            # (A, 1, 6, 2) 누적 변위
        with torch.no_grad():
            c, _ = pd.rescore_splat(s["cls"][None].float().clone(), s["reg"][None].float(), torch.ones(1, len(o), 1),
                                    torch.as_tensor(mreg[None], dtype=torch.float32), torch.as_tensor(A[None], dtype=torch.float32),
                                    torch.as_tensor(cf[None], dtype=torch.float32), sigma_v=sv, penalty=lam)
        sel[k] = int(c[0].argmax())
    return sel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["O", "T", "S", "Td", "Tr"]); ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--root", default=os.path.join(W, "nusc_train")); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no_full_check", action="store_true", help="스모크 전용")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(4)
    res = {}; ref_tok = None; per = {}
    for s in a.seeds:
        for arm in a.arms:
            p = os.path.join(a.root, f"{arm}_s{s}", "dump.pt")
            if not os.path.exists(p):
                print("없음", p); continue
            d = torch.load(p, map_location="cpu", weights_only=False)
            S = d["samples"]
            tok = [x["token"] for x in S]
            if ref_tok is None:
                ref_tok = tok
            if tok != ref_tok:
                raise RuntimeError(f"{arm} s{s} 표본 순서 다름")
            if arm == "O" and not a.no_full_check:
                full = torch.load(FULL.format(s), map_location="cpu", weights_only=False)["samples"]
                sc0 = S[0]["scene"]; md = 0.0; nchk = 0
                assert S[0]["idx"] == 0
                for x in S:
                    if x["scene"] != sc0:
                        break
                    f = full[x["idx"]]; assert f["token"] == x["token"]
                    md = max(md, float((f["cls"] - x["cls"]).abs().max()), float((f["reg"] - x["reg"]).abs().max())); nchk += 1
                del full
                if md > 1e-4:
                    raise RuntimeError(f"O s{s} 첫 장면 재현 실패 최대 차 {md}")
                res[f"O_s{s}_repro"] = dict(n=nchk, maxdiff=md)
            ev = np.array([x["fut"] is not None for x in S])
            PL = np.stack([x["plan"][:6, :2] for x in S]); GT = np.stack([x["gt"] for x in S]); REG = np.stack([x["reg"].numpy() for x in S])
            l2 = np.sqrt(((PL - GT) ** 2).sum(-1)); l2o = np.sqrt(((REG - GT[:, None]) ** 2).sum(-1))
            trajs = [[PL[k]] for k in range(len(S))]
            sv = float(d["cfg_options"]["model.head.onedecoder_head.plan_decoder.splat_sigma_v"])
            lam = float(d["cfg_options"]["model.head.onedecoder_head.plan_decoder.splat_penalty"])
            selR = teacher_rescore(S, None, sv, lam)
            for k in range(len(S)):
                trajs[k].append(REG[k, selR[k]])
            jobs = [(trajs[k], GT[k], S[k]["fut"]) for k in np.where(ev)[0]]
            with get_context("fork").Pool(a.workers) as pool:
                cols = pool.map(_coll, jobs, chunksize=16)
            C = np.stack(cols)                                                              # (n_ev, 2, 6)
            l2R = np.sqrt(((REG[np.arange(len(S)), selR] - GT) ** 2).sum(-1))
            scenes = np.array([x["scene"] for x in S])[ev]
            per[(arm, s)] = dict(l2=hz(l2[ev]), col=hz(C[:, 0].astype(np.float64)), l2R=hz(l2R[ev]), colR=hz(C[:, 1].astype(np.float64)),
                                 orc=hz(l2o[ev]).min(1), scenes=scenes)
            res[f"{arm}_s{s}"] = dict(L2=float(per[(arm, s)]["l2"].mean()), col_pct=100 * float(per[(arm, s)]["col"].mean()),
                                      L2_R=float(per[(arm, s)]["l2R"].mean()), col_R_pct=100 * float(per[(arm, s)]["colR"].mean()),
                                      oracle16=float(per[(arm, s)]["orc"].mean()), n_eval=int(ev.sum()), diag=d.get("diag_mean"))
            print(arm, s, res[f"{arm}_s{s}"], flush=True)
    # 판정(§4.2 train 선별) — 각 변형 V ∈ {T, Td} 대 O·S
    seeds = a.seeds
    gate = {}
    rng = np.random.RandomState(0)
    for V in ("T", "Td", "Tr"):
        if not all((V, s) in per and ("O", s) in per and ("S", s) in per for s in seeds):
            continue
        dLO = [per[(V, s)]["l2"].mean() - per[("O", s)]["l2"].mean() for s in seeds]
        dLS = [per[(V, s)]["l2"].mean() - per[("S", s)]["l2"].mean() for s in seeds]
        dC = [100 * (per[(V, s)]["col"].mean() - per[("O", s)]["col"].mean()) for s in seeds]
        # 장면 부트스트랩(3 시드 평균 표본 차)
        sc = per[(V, seeds[0])]["scenes"]; us = np.unique(sc); gi = [np.where(sc == u)[0] for u in us]
        dS = np.mean([per[(V, s)]["l2"] - per[("S", s)]["l2"] for s in seeds], 0)
        dO = np.mean([per[(V, s)]["l2"] - per[("O", s)]["l2"] for s in seeds], 0)
        bs_S, bs_O = [], []
        for _ in range(10000):
            pick = np.concatenate([gi[k] for k in rng.randint(0, len(us), len(us))])
            bs_S.append(dS[pick].mean()); bs_O.append(dO[pick].mean())
        g = dict(dL2_VO=dLO, dL2_VS=dLS, dcol_VO_pp=dC, mean_dL2_VO=float(np.mean(dLO)), mean_dL2_VS=float(np.mean(dLS)), mean_dcol_VO_pp=float(np.mean(dC)),
                 boot95_hi_VS=float(np.percentile(bs_S, 95)), boot95_hi_VO=float(np.percentile(bs_O, 95)))
        g["S1_effect"] = bool(g["mean_dL2_VO"] <= -0.005 and all(x < 0 for x in dLO))
        g["S2_attrib"] = bool(g["mean_dL2_VS"] < 0 and all(x < 0 for x in dLS) and g["boot95_hi_VS"] < 0)
        g["S3_col"] = bool(g["mean_dcol_VO_pp"] <= 0.02)
        g["PASS"] = bool(g["S1_effect"] and g["S2_attrib"] and g["S3_col"]) if V != "Tr" else None
        gate[V] = g
        print(V, json.dumps(g, default=float), flush=True)
    out = dict(per_run=res, gate=gate, note="train 부분집합(stride 10 장면) 선별. 판정 = 사전 등록 §4.2. Tr 은 진단(판정 밖). R(교사 장 재채점)은 §3.3 보고 전용.")
    json.dump(out, open(os.path.join(a.root, "screen.json"), "w"), indent=1, default=float, ensure_ascii=False)


if __name__ == "__main__":
    main()
