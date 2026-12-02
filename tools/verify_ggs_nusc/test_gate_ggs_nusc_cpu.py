# 신규(2026-12-01): GGS-N 판정(tools/nuscenes/ggs/gate_ggs_nusc.py decide) 합성 자료 단위 시험 — GPU·실제 결과 안 씀.
#   표본별 (L2, col, minL2, scene) 를 군·시드별로 만들어 §4.2 의 각 문턱이 의도대로 갈리는지 확인. + stp3 정의 = 평가기 누적 평균 식.
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_ggs_nusc/test_gate_ggs_nusc_cpu.py
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from tools.nuscenes.ggs.gate_ggs_nusc import decide, stp3  # noqa: E402

FAIL = []


def check(n, c, d=""):
    print(("PASS " if c else "FAIL ") + n + (f"  ({d})" if d else ""), flush=True)
    c or FAIL.append(n)


def make(dG=-0.03, dshuf=-0.03, doff=-0.03, colG=0.0, noise=0.02, seed_bad=None, n_sc=80, per=10):
    rng = np.random.default_rng(1)
    toks = [f"t{i}" for i in range(n_sc * per)]
    sc = [f"s{i // per}" for i in range(n_sc * per)]
    base = rng.uniform(0.3, 0.8, len(toks))
    M = {}
    for s in (0, 1, 2):
        for arm, d in (("none", 0.0), ("Gshuf", dG - dshuf), ("Goff", dG - doff), ("G", dG)):
            dd = d if not (seed_bad == s and arm == "G") else 0.02
            l2 = base + dd + rng.normal(0, noise, len(toks))
            col = np.zeros(len(toks)); col[: int(round(len(toks) * (0.001 + (colG if arm == "G" else 0) / 100)))] = 1
            M[(arm, s)] = {t: (float(l2[i]), float(col[i]), float(l2[i] - 0.2), sc[i]) for i, t in enumerate(toks)}
    return M


r = decide(make(), n_boot=2000)
check("G1 모든 효과 충분 → PASS", r["passed"], r["verdict"])
r = decide(make(dG=-0.005), n_boot=2000)
check("G2 ΔL2(G−none) −0.005 > −0.010 → FAIL", not r["passed"] and not r["criteria"]["1_dL2_G_none<=-0.010_all_seeds<0"])
r = decide(make(dshuf=-0.002), n_boot=2000)
check("G3 G−shuf 차 작음 → FAIL(기여 아님)", not r["passed"] and r["verdict"].startswith("FAIL(기여 아님)"))
r = decide(make(doff=-0.002), n_boot=2000)
check("G4 G−off 차 작음 → FAIL(기여 아님)", not r["passed"] and not r["criteria"]["4_dL2_G_off<=-0.010_all_seeds<0"])
r = decide(make(colG=0.5), n_boot=2000)
check("G5 충돌 +0.5 %p → FAIL", not r["passed"] and not r["criteria"]["2_dcol_G_none<=+0.02pp"], f"{r['dcol_G_none_pp']:.3f}")
r = decide(make(dG=-0.012, dshuf=-0.012, doff=-0.012, noise=0.3, n_sc=20, per=3), n_boot=2000)
check("G6 잡음 큼·장면 적음 → 부트스트랩 문턱에서 FAIL", not r["criteria"]["5_boot_p99.17<0_three"])
r = decide(make(seed_bad=1), n_boot=2000)
check("G7 한 시드 ΔL2 > 0 → FAIL", not r["criteria"]["1_dL2_G_none<=-0.010_all_seeds<0"])
v = np.arange(1, 7, dtype=float)[None]
check("G8 stp3 = ((1+2)/2 + (1..4)/4 + (1..6)/6)/3", abs(stp3(v)[0] - (1.5 + 2.5 + 3.5) / 3) < 1e-12)
M = make(); M[("G", 2)] = dict(list(M[("G", 2)].items())[:-1])
try:
    decide(M, n_boot=10); ok = False
except SystemExit:
    ok = True
check("G9 군 사이 표본 token 집합 다르면 멈춤", ok)
print("결과:", "모두 통과" if not FAIL else f"실패 {FAIL}")
sys.exit(1 if FAIL else 0)
