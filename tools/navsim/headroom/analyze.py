# 수정(2026-11-16): 선택 여유(headroom) 진단 — 신규 파일. score_modes.py 의 scores.npz → 선택 vs 최선(16 중) 표. numpy 만.
"""사용: python tools/navsim/headroom/analyze.py --scores name=<scores.npz> [name2=<...>] --out <json>
정의(모두 장면 평균, ×100):
  sel      = 모델 선택 모드(rescore 후 argmax)의 EPDMS / 하위 점수
  oracle   = 16 모드 중 EPDMS 최대(동점이면 선택 모드, 아니면 낮은 색인) — 상한
  mean16   = 16 모드 평균(무작위 선택 기댓값), worst = 최소
  safe_then_model = NC·DAC·DDC·TLC 가 모두 1 인 모드 중 모델 점수 최대(없으면 모델 선택) — 완벽한 안전 판정기만 더했을 때
  nc_dac_then_model = NC = 1 ∧ DAC = 1 인 모드 중 모델 점수 최대(없으면 선택)
  실패: NC 실패 = nc < 1(0 또는 0.5), DAC 실패 = dac < 1. "구제 가능" = 선택이 실패인데 다른 모드 중 NC = 1 ∧ DAC = 1 이 있음.
"""
import argparse
import json

import numpy as np

NAMES = ["nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc"]


def boot_ci(x, n=2000, seed=0):
    r = np.random.default_rng(seed)
    m = np.array([x[r.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def pick_among(mask, score, fallback):
    s = np.where(mask, score, -np.inf)
    idx = s.argmax(1)
    return np.where(mask.any(1), idx, fallback)


def analyze(path):
    z = np.load(path)
    E, S, sel, resc = z["epdms"], z["subscores"], z["sel"].astype(int), z["resc16"].astype(np.float64)
    n = len(E)
    ar = np.arange(n)
    e_sel = E[ar, sel]
    emax = E.max(1)
    is_max = np.isclose(E, emax[:, None], atol=1e-9)
    orc = np.where(is_max[ar, sel], sel, is_max.argmax(1))
    nc, dac = S[..., 0], S[..., 1]
    mult = S[..., :4].prod(-1)
    ok_nd = (nc >= 1) & (dac >= 1)
    sel_fail_nd = ~ok_nd[ar, sel]
    sel_fail_nc = nc[ar, sel] < 1
    sel_fail_dac = dac[ar, sel] < 1
    any_ok_nd = ok_nd.any(1)
    sel_fail_mult = mult[ar, sel] < 1
    any_ok_mult = (mult >= 1).any(1)
    safe_pick = pick_among(mult >= 1, resc, sel)
    nd_pick = pick_among(ok_nd, resc, sel)
    rank = (E > e_sel[:, None] + 1e-9).sum(1)            # 선택보다 엄격히 좋은 모드 수
    order = np.argsort(-resc, 1)
    # 모델 점수–EPDMS 순위 상관(장면별 Spearman, 상수 장면 제외)
    rho = []
    for i in range(n):
        if E[i].std() < 1e-9 or resc[i].std() < 1e-12:
            continue
        a = np.argsort(np.argsort(resc[i])); b = np.argsort(np.argsort(E[i]))
        rho.append(np.corrcoef(a, b)[0, 1])
    res = dict(
        n=int(n),
        epdms=dict(sel=float(e_sel.mean() * 100), sel_ci=[c * 100 for c in boot_ci(e_sel)],
                   oracle=float(emax.mean() * 100), gap=float((emax - e_sel).mean() * 100),
                   gap_ci=[c * 100 for c in boot_ci(emax - e_sel)],
                   mean16=float(E.mean() * 100), worst=float(E.min(1).mean() * 100),
                   safe_then_model=float(E[ar, safe_pick].mean() * 100), nc_dac_then_model=float(E[ar, nd_pick].mean() * 100),
                   top2_oracle=float(np.maximum(E[ar, order[:, 0]], E[ar, order[:, 1]]).mean() * 100),
                   top4_oracle=float(np.max(np.take_along_axis(E, order[:, :4], 1), 1).mean() * 100)),
        subscores_sel={k: float(S[ar, sel, j].mean() * 100) for j, k in enumerate(NAMES)},
        subscores_oracle={k: float(S[ar, orc, j].mean() * 100) for j, k in enumerate(NAMES)},
        subscores_mean16={k: float(S[..., j].mean() * 100) for j, k in enumerate(NAMES)},
        fail=dict(
            sel_nc_fail=float(sel_fail_nc.mean()), sel_dac_fail=float(sel_fail_dac.mean()),
            sel_nc_or_dac_fail=float(sel_fail_nd.mean()),
            sel_nc_or_dac_fail_with_passing_alt=float((sel_fail_nd & any_ok_nd).mean()),
            frac_of_nc_dac_failures_rescuable=float((sel_fail_nd & any_ok_nd).sum() / max(1, sel_fail_nd.sum())),
            all16_fail_nc_or_dac=float((~any_ok_nd).mean()),
            sel_nc_fail_rescuable=float((sel_fail_nc & (nc >= 1).any(1)).sum() / max(1, sel_fail_nc.sum())),
            sel_dac_fail_rescuable=float((sel_fail_dac & (dac >= 1).any(1)).sum() / max(1, sel_fail_dac.sum())),
            sel_multiplicative_fail=float(sel_fail_mult.mean()),
            frac_of_mult_failures_rescuable=float((sel_fail_mult & any_ok_mult).sum() / max(1, sel_fail_mult.sum())),
            all16_fail_multiplicative=float((~any_ok_mult).mean()),
            mode_fail_rate_nc_or_dac=float((~ok_nd).mean())),
        selection=dict(
            sel_is_top1_incl_ties=float(is_max[ar, sel].mean()),
            sel_is_unique_top1=float((is_max[ar, sel] & (is_max.sum(1) == 1)).mean()),
            all16_equal_epdms=float((E.max(1) - E.min(1) < 1e-9).mean()),
            mean_modes_strictly_better=float(rank.mean()),
            frac_gap_ge_0p05=float(((emax - e_sel) >= 0.05).mean()),
            frac_gap_ge_0p2=float(((emax - e_sel) >= 0.2).mean()),
            spearman_modelscore_vs_epdms_mean=float(np.mean(rho)) if rho else None, n_spearman=len(rho),
            rescore_changed_frac=float((resc < z["raw16"] - 1.0).any(-1).mean()),
            raw_logit_spread_mean=float((z["raw16"].max(1) - z["raw16"].min(1)).mean())),
        gap_decomposition=dict(
            gap_from_scenes_sel_mult_fail=float(((emax - e_sel) * sel_fail_mult).mean() * 100),
            gap_from_scenes_sel_mult_ok=float(((emax - e_sel) * ~sel_fail_mult).mean() * 100)),
        source=path)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for s in a.scores:
        name, p = s.split("=", 1)
        out[name] = analyze(p)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    for k, r in out.items():
        print(f"== {k} (n={r['n']})")
        print(json.dumps({x: r[x] for x in ("epdms", "subscores_sel", "subscores_oracle", "fail", "selection", "gap_decomposition")}, indent=1))


if __name__ == "__main__":
    main()
