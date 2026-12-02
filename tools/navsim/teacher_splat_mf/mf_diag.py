# 신규(2026-12-01): MeanFlow G1 불통과 원인 진단(CPU, 판정 아님). old tune 9,002 token × 3 시드, ctrl/mf/gmn 덤프·채점.
"""가설 (a) 점수 보정 어긋남: 비거부 후보 안 점수(resc)–EPDMS 스피어만, 선택 후보의 EPDMS 순위, 선택 = 오라클 비율, 같은 앵커 k 대응.
(b) 후보 질: 16 후보 전체 하위 점수 평균, 거부 비율과 거부 후보의 실제 NC/DAC 실패율.
(c) 시간 일관성: 첫 점(0.5 s) 속도·가속이 자차 현재와 얼마나 어긋나는지(|v_0.5 − v_ego|, 첫 구간 가속), 후보 HC 실패율."""
import json
import os

import numpy as np

R = "results/meanflow_20261130/dump"


def spearman_rows(a, b, m):
    out = []
    for i in range(len(a)):
        k = m[i]
        if k.sum() < 3:
            continue
        x = np.argsort(np.argsort(a[i, k])); y = np.argsort(np.argsort(b[i, k]))
        if x.std() == 0 or y.std() == 0:
            continue
        out.append(np.corrcoef(x, y)[0, 1])
    return float(np.mean(out))


def main():
    res = {}
    for arm in ("ctrl", "mf", "gmn"):
        for s in (0, 1, 2):
            m = np.load(f"{R}/{arm}_s{s}/modes.npz"); z = np.load(f"{R}/{arm}_s{s}/score/scores.npz")
            n = len(m["tokens"]); ar = np.arange(n)
            ep, sub, sel, veto, resc = z["epdms"], z["subscores"], m["sel"], m["veto16"], m["resc16"]
            nv = ~veto
            names = [str(x) for x in z["subscore_names"]]
            rk = (ep > ep[ar, sel][:, None]).sum(1)   # 선택보다 나은 후보 수(0 = 최선)
            nvmax = np.where(nv, ep, -np.inf).max(1)
            poses = m["poses16"]; ego = z["ego"]; v0 = np.hypot(ego[:, 3], ego[:, 4])
            v05 = np.linalg.norm(poses[:, :, 0, :2], axis=-1) / 0.5
            v10 = np.linalg.norm(poses[:, :, 1, :2] - poses[:, :, 0, :2], axis=-1) / 0.5
            hc = sub[..., names.index("history_comfort")]
            r = dict(top1=float(ep[ar, sel].mean() * 100), oracle_nv=float(np.where(np.isfinite(nvmax), nvmax, ep[ar, sel]).mean() * 100),
                     spearman_resc_epdms_nv=spearman_rows(resc, ep, nv), sel_is_best_nv=float((ep[ar, sel] >= nvmax - 1e-9).mean()),
                     sel_rank_mean=float(rk.mean()), veto_rate=float(veto.mean()),
                     veto_true_nc_fail=float((sub[..., 0][veto] < 1).mean()) if veto.any() else None,
                     nonveto_nc_fail=float((sub[..., 0][nv] < 1).mean()),
                     cand_sub_mean={nm: float(sub[..., i].mean() * 100) for i, nm in enumerate(names)},
                     sel_sub_mean={nm: float(sub[ar, sel, i].mean() * 100) for i, nm in enumerate(names)},
                     cand_epdms_mean=float(ep.mean() * 100),
                     dv05_abs=float(np.abs(v05 - v0[:, None]).mean()), acc_first=float(np.abs(v10 - v05).mean() / 0.5),
                     hc_fail_cand=float((hc < 1).mean()), hc_fail_sel=float((hc[ar, sel] < 1).mean()))
            res[f"{arm}_s{s}"] = r
            print(arm, s, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, dict)}), flush=True)
    # 같은 앵커 k 대응: mf 후보 k 와 ctrl 후보 k 의 끝점 거리·EPDMS 차
    for arm in ("mf", "gmn"):
        for s in (0, 1, 2):
            a = np.load(f"{R}/ctrl_s{s}/modes.npz"); b = np.load(f"{R}/{arm}_s{s}/modes.npz")
            za = np.load(f"{R}/ctrl_s{s}/score/scores.npz"); zb = np.load(f"{R}/{arm}_s{s}/score/scores.npz")
            assert (a["tokens"] == b["tokens"]).all()
            dend = np.linalg.norm(a["poses16"][:, :, -1, :2] - b["poses16"][:, :, -1, :2], axis=-1)
            rr = dict(end_dist_med=float(np.median(dend)), raw_corr=float(np.corrcoef(a["raw16"].ravel(), b["raw16"].ravel())[0, 1]),
                      sel_same=float((a["sel"] == b["sel"]).mean()), d_epdms_same_k=float((zb["epdms"] - za["epdms"]).mean() * 100))
            res[f"pair_{arm}_s{s}"] = rr
            print("pair", arm, s, json.dumps({k: round(v, 4) for k, v in rr.items()}), flush=True)
    json.dump(res, open("results/teacher_splat_mf_20261201/mf_diag.json", "w"), indent=1)


if __name__ == "__main__":
    main()
