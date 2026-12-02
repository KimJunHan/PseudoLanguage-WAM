# 신규(2026-12-02): Teacher-Splatted Selective Diffusion L1 NAVSIM train 선별 판정(CPU, 사전 등록 §4.2 NAVSIM 식).
#   입력 = 군·시드별 <root>/<arm>_s<s>/modes.npz(dump_navsim.py) + score/scores.npz(tools/navsim/ec_consistency/score_chain_states.py — 공식 devkit
#   pdm_score 경로, navtrain 지표 캐시, EC 제외 EPDMS). 지표 = 배포 선택(sel = 박스 재채점 argmax) 후보의 EPDMS ×100 token 평균(GGS-G1 top1 과 같은 정의).
#   S1 ΔEPDMS(V−O) ≥ +0.3·세 시드 > 0, S2 ΔEPDMS(V−S) 평균 > 0·세 시드 > 0·로그 부트스트랩(10,000, 난수 0) 5 백분위 > 0. S3 없음.
#   사용: CUDA_VISIBLE_DEVICES="" python tools/teacher_splat_diff/score_navsim.py --root results/teacher_splat_diff_20261202/navsim_train
import argparse
import json
import os
import os.path as osp

import numpy as np


def load(d):
    m = np.load(osp.join(d, "modes.npz"), allow_pickle=False)
    s = np.load(osp.join(d, "score", "scores.npz"), allow_pickle=False)
    if not (np.array_equal(m["tokens"], s["tokens"]) and np.array_equal(m["sel"], s["sel"])):
        raise RuntimeError(f"{d}: 덤프·채점 token/sel 불일치")
    ep = s["epdms"].astype(np.float64)
    if not np.isfinite(ep).all():
        raise RuntimeError(f"{d}: 비유한 EPDMS")
    ar = np.arange(len(m["sel"]))
    return dict(tokens=m["tokens"], top1=ep[ar, m["sel"]] * 100, oracle=ep.max(1) * 100, log=s["log_name"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--arms", nargs="+", default=["O", "T", "S", "Td", "Tr"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    P, res, ref = {}, {}, None
    for s in a.seeds:
        for arm in a.arms:
            d = osp.join(a.root, f"{arm}_s{s}")
            if not osp.exists(osp.join(d, "score", "scores.npz")):
                print("없음", d); continue
            z = load(d)
            ref = z["tokens"] if ref is None else ref
            if not np.array_equal(ref, z["tokens"]):
                raise RuntimeError(f"{d}: token 순서 다름")
            P[(arm, s)] = z
            res[f"{arm}_s{s}"] = dict(EPDMS=float(z["top1"].mean()), oracle16=float(z["oracle"].mean()), n=len(z["top1"]))
            print(arm, s, res[f"{arm}_s{s}"], flush=True)
    gate = {}; rng = np.random.RandomState(0)
    for V in ("T", "Td", "Tr"):
        if not all((V, s) in P and ("O", s) in P and ("S", s) in P for s in a.seeds):
            continue
        dO = [P[(V, s)]["top1"].mean() - P[("O", s)]["top1"].mean() for s in a.seeds]
        dS = [P[(V, s)]["top1"].mean() - P[("S", s)]["top1"].mean() for s in a.seeds]
        lg = P[(V, a.seeds[0])]["log"]; us = np.unique(lg); gi = [np.where(lg == u)[0] for u in us]
        dd = np.mean([P[(V, s)]["top1"] - P[("S", s)]["top1"] for s in a.seeds], 0)
        bs = [dd[np.concatenate([gi[k] for k in rng.randint(0, len(us), len(us))])].mean() for _ in range(10000)]
        g = dict(dEPDMS_VO=dO, dEPDMS_VS=dS, mean_dEPDMS_VO=float(np.mean(dO)), mean_dEPDMS_VS=float(np.mean(dS)), boot5_lo_VS=float(np.percentile(bs, 5)))
        g["S1_effect"] = bool(g["mean_dEPDMS_VO"] >= 0.3 and all(x > 0 for x in dO))
        g["S2_attrib"] = bool(g["mean_dEPDMS_VS"] > 0 and all(x > 0 for x in dS) and g["boot5_lo_VS"] > 0)
        g["PASS"] = bool(g["S1_effect"] and g["S2_attrib"]) if V != "Tr" else None
        gate[V] = g
        print(V, json.dumps(g, default=float), flush=True)
    json.dump(dict(per_run=res, gate=gate, note="NAVSIM navtrain 순위 35000..36999 창 선별, 사전 등록 §4.2."),
              open(osp.join(a.root, "screen.json"), "w"), indent=1, default=float, ensure_ascii=False)


if __name__ == "__main__":
    main()
