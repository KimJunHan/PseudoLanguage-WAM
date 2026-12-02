# 신규(2026-12-01): T1-G1 판정 (docs/teacher_linked_splat_meanflow_20261201.md §2.2 — 규칙은 결과 전에 고정).
"""O16 = 비거부 16 후보 최대 EPDMS(모두 거부 → sel), O17 = max(O16, τ_T), O17S = max(O16, τ_S). 모두 EC 제외 /14 식, token 평균 × 100.
통과 = 3 시드 평균 (O17 − O16) ≥ +0.30 그리고 3 시드 평균 (O17 − O17S) ≥ +0.15 그리고 세 시드 모두 (O17 − O17S) > 0.
진단: teacher_alone, top1, 현 최고 선택(pcm_ag_lang θ0) token EPDMS, 교사가 비거부 16 개 모두보다 나은 비율, 로그 부트스트랩 95 %.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "epdms92"))
from common92 import SL, TS  # noqa: E402

W = "results/teacher_splat_mf_20261201"
PICK = "results/navsim_epdms91_20261130/tune_a/pick_pcm_ag_lang_0.0_s{}.npy"


def boot(x, logs, n=2000):
    u, inv = np.unique(logs, return_inverse=True)
    s = np.bincount(inv, weights=x); c = np.bincount(inv)
    idx = np.random.default_rng(0).integers(0, len(u), size=(n, len(u)))
    m = s[idx].sum(1) / c[idx].sum(1) * 100
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    tr = np.load(os.path.join(W, "teacher_traj_tune.npz")); sc = np.load(os.path.join(W, "t1_scores.npz"))
    assert (tr["tokens"] == sc["tokens"]).all()
    eT, eS = sc["epdms"][:, 0], sc["epdms"][:, 1]
    res = dict(seeds={}, teacher_alone=float(eT.mean() * 100), shuffled_alone=float(eS.mean() * 100),
               teacher_sub_mean={nm: float(v) for nm, v in zip(["nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc"], sc["sub"][:, 0].mean(0) * 100)})
    dA, dB = [], []
    for s in (0, 1, 2):
        d = SL.load_multi(TS.tune_dirs(s, "ext"), os.path.join(TS.W, "chains_ext.npz"), "tune", os.path.join(TS.W, "ego_infos_ext.npz"))
        assert (d["tokens"] == tr["tokens"]).all()
        n = len(d["sel"]); ar = np.arange(n)
        top1 = d["epdms"][ar, d["sel"]]
        nv = np.where(d["veto"], -np.inf, d["epdms"]).max(1); O16 = np.where(np.isfinite(nv), nv, top1)
        O17 = np.maximum(O16, eT); O17S = np.maximum(O16, eS)
        pk = np.load(PICK.format(s)); cur = d["epdms"][ar, pk]
        r = dict(top1=top1.mean() * 100, O16=O16.mean() * 100, O17=O17.mean() * 100, O17S=O17S.mean() * 100,
                 d_teacher=(O17 - O16).mean() * 100, d_shuf=(O17S - O16).mean() * 100, d_T_minus_S=(O17 - O17S).mean() * 100,
                 ci_T_minus_S=boot(O17 - O17S, d["log"]), cur_best_pick=cur.mean() * 100,
                 frac_teacher_beats_all_nv=float((eT > O16).mean()), frac_shuf_beats_all_nv=float((eS > O16).mean()),
                 teacher_minus_curpick=(eT - cur).mean() * 100)
        res["seeds"][f"s{s}"] = {k: (float(v) if not isinstance(v, list) else v) for k, v in r.items()}
        dA.append(r["d_teacher"]); dB.append(r["d_T_minus_S"])
        print(f"[s{s}] " + " ".join(f"{k} {v:.3f}" for k, v in r.items() if not isinstance(v, list)), flush=True)
    ok = np.mean(dA) >= 0.30 and np.mean(dB) >= 0.15 and all(x > 0 for x in dB)
    res.update(mean_d_teacher=float(np.mean(dA)), mean_d_T_minus_S=float(np.mean(dB)), pass_T1_G1=bool(ok),
               rule="mean(O17−O16) ≥ +0.30 & mean(O17−O17S) ≥ +0.15 & 모든 시드 (O17−O17S) > 0")
    print(f"teacher_alone {res['teacher_alone']:.3f} shuf_alone {res['shuffled_alone']:.3f} | 평균 ΔO {np.mean(dA):+.3f} 평균 (T−S) {np.mean(dB):+.3f} → {'PASS' if ok else 'FAIL'}")
    json.dump(res, open(os.path.join(W, "t1_gate.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
