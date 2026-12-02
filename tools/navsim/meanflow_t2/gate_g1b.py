# 신규(2026-12-01): MeanFlow G1b 판정(학습안 — T2 교사 cross-attn + 운동학 손실). 규칙은 docs/teacher_linked_splat_meanflow_20261201.md §10.3
#   에 학습 시작 전에 고정했고 이 파일은 그 규칙을 그대로 옮긴다(결과 본 뒤 바꾸지 않음). navtrain 옛 tune 9,002 token 만.
#   대조 ctrl = G1 관문의 ctrl_s{s} 덤프·채점(같은 시작 가중치·길이·창, results/meanflow_20261130/dump) — 다시 학습하지 않는다.
#   G1b-MF(군 G):  ① 평균 Δoracle_nv(G − ctrl) ≥ +0.30, 세 시드 > 0  ② 세 시드 모두 Δtop1(G − ctrl) ≥ −0.10
#                  ③ 3 시드 평균 토큰 Δoracle_nv 의 로그 단위 부트스트랩(2,000 회, 시드 0) 2.5 백분위 > 0
#   G1b-T(교사):   대조 C ∈ {S(섞기), O(끔)} 각각 평균 Δtop1(G − C) ≥ +0.10·세 시드 > 0 그리고 평균 Δoracle_nv(G − C) ≥ +0.10·세 시드 > 0
#   G1b PASS = G1b-MF 그리고 G1b-T. (O 가 G1b-MF 를 통과하고 G1b-T 가 실패하면 "MeanFlow 개선이나 교사 기여 아님"으로 보고.)
import argparse
import json
import os
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), "..", "meanflow"))
from gate_mf import load, per_token, summarize  # noqa: E402

KEYS = ("top1", "oracle_nv", "oracle_all", "div_end", "lat_spread")


def boot_lo(delta, logs, pct=2.5, n=2000, seed=0):
    u, inv = np.unique(logs, return_inverse=True)
    s, c = np.bincount(inv, weights=delta), np.bincount(inv)
    idx = np.random.default_rng(seed).integers(0, len(u), size=(n, len(u)))
    return float(np.percentile(s[idx].sum(1) / c[idx].sum(1) * 100, pct))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ctrl-root", default="results/meanflow_20261130")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = (0, 1, 2)
    Z = {(arm, s): load(osp.join(a.root if arm != "ctrl" else a.ctrl_root, "dump", f"{arm}_s{s}"))
         for arm in ("ctrl", "G", "S", "O") for s in seeds}
    for (arm, s), z in Z.items():
        if not np.array_equal(z["tokens"], Z[("ctrl", s)]["tokens"]):
            raise RuntimeError(f"{arm} s{s}: token 이 ctrl 과 다름")
    S = {k: summarize(z) for k, z in Z.items()}
    res = dict(summary={f"{k[0]}_s{k[1]}": v[0] for k, v in S.items()})

    def delta(x, y, key):
        return np.array([S[(x, s)][0][key] - S[(y, s)][0][key] for s in seeds])

    out = {}
    for arm in ("G", "S", "O"):
        dO, dT = delta(arm, "ctrl", "oracle_nv"), delta(arm, "ctrl", "top1")
        pooled = sum(S[(arm, s)][1]["oracle_nv"] - S[("ctrl", s)][1]["oracle_nv"] for s in seeds) / 3
        lo = boot_lo(pooled, Z[("ctrl", 0)]["log"])
        ok = dO.mean() >= 0.30 and (dO > 0).all() and (dT >= -0.10).all() and lo > 0
        out[arm] = dict(d_oracle_nv=dO.tolist(), d_top1=dT.tolist(), boot_lo=lo, pass_MF=bool(ok))
        print(f"[{arm} vs ctrl] Δoracle_nv {dO.mean():+.3f} {dO.round(3)} | Δtop1 {dT.mean():+.3f} {dT.round(3)} | 부트 하한 {lo:+.3f} → "
              f"{'PASS' if ok else 'FAIL'}")
    tch = {}
    for c in ("S", "O"):
        dT, dO = delta("G", c, "top1"), delta("G", c, "oracle_nv")
        ok = dT.mean() >= 0.10 and (dT > 0).all() and dO.mean() >= 0.10 and (dO > 0).all()
        tch[c] = dict(d_top1=dT.tolist(), d_oracle_nv=dO.tolist(), pass_=bool(ok))
        print(f"[G vs {c}] Δtop1 {dT.mean():+.3f} {dT.round(3)} | Δoracle_nv {dO.mean():+.3f} {dO.round(3)} → {'PASS' if ok else 'FAIL'}")
    pT = all(v["pass_"] for v in tch.values())
    res.update(vs_ctrl=out, teacher=tch, pass_G1b_MF=out["G"]["pass_MF"], pass_G1b_T=bool(pT),
               pass_G1b=bool(out["G"]["pass_MF"] and pT))
    res["decision"] = ("PASS → (c) 선택기 재학습·G2 전체 파이프라인은 사용자 승인 뒤" if res["pass_G1b"] else
                       ("FAIL(교사 기여 아님: O 가 MF 기준 통과)" if out["O"]["pass_MF"] and not pT else "FAIL → 멈춤"))
    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("판정:", res["decision"])


if __name__ == "__main__":
    main()
