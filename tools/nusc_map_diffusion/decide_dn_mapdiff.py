# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. docs/nusc_dn_mapdiff_20261130.md §0 의 유지/버림 규칙을 그대로 계산한다(측정 전 고정).
#   갈래: LD = 언어 + DN(체인 결과), C = 대조(같은 길이·lr 미세 조정, 정제기 없음), T = 처리(정제기 + 교사). 시드 = SFT 시드 0·1·2, val 시드당 1 회.
#   잡음폭 δ(지표별) = 세 갈래 각각의 시드 범위(max − min) 중 최댓값.
#   K1 시드마다 지도 mAP(T) > 지도 mAP(LD)
#   K2 평균 Δ지도(T − LD) > δ_지도
#   K3 보호 지표(인지·계획)가 LD 대비 잡음폭을 넘게 나빠지지 않음(좋은 쪽 기준 Δ < −δ 이면 실패)
#   K4 정제기 몫: 시드마다 지도(T) > 지도(C) 이고 평균 Δ지도(T − C) > 0
#   판정: K1∧K2∧K3∧K4 → 유지(keep). 그 밖 → 버림(drop), 이유 표시. 관문 R2 실패와 같은 '방향만 맞고 잡음 안' 은 버림.
#   사용: python tools/nusc_map_diffusion/decide_dn_mapdiff.py --out results/nusc_dn_mapdiff_20261130/verdict.json
import argparse
import ast
import glob
import json
import re

import numpy as np

ARMS = {"LD": "results/eval_hipad_nusc_dnfinal_lang_stage3_sft_mcmc_s{s}_ema_det_sel",
        "C": "results/eval_hipad_nusc_dnfinal_lang_ftctl_stage3_sft_mcmc_s{s}_ema_det_sel",
        "T": "results/eval_hipad_nusc_dnfinal_lang_mapdiff_stage3_sft_mcmc_s{s}_ema_det_sel"}
SEEDS = (0, 1, 2)
PRIMARY = "mAP_normal"
# (이름, 높을수록 좋음)
GUARD = [("mAP", True), ("NDS", True), ("tracking/amota", True), ("tracking_raw/amota", True),
         ("mATE", False), ("mASE", False), ("mAOE", False), ("mAVE", False), ("mAAE", False), ("tracking/ids", False),
         ("car_min_ade_err", False), ("pedestrian_min_ade_err", False), ("car_EPA", True), ("pedestrian_EPA", True),
         ("L2_avg", False), ("col_avg", False)]
REPORT = ["ped_crossing", "divider", "boundary", "L2_1s", "L2_2s", "L2_3s", "col_1s", "col_2s", "col_3s"]
TARGET_MAP = 0.5729   # 레이더 토큰 최종(3 시드 평균) — 보고용


def last_metrics(out):
    logs = sorted(glob.glob(f"{out}/eval_*.log"))
    if not logs:
        raise SystemExit(f"평가 기록 없음 {out}")
    for l in reversed(open(logs[-1]).read().splitlines()):
        if l.startswith("{'mAP'"):
            return {k: (float(v) if isinstance(v, str) else v) for k, v in
                    ast.literal_eval(re.sub(r"\b(nan|inf)\b", r"'\1'", l)).items()}
    raise SystemExit(f"지표 줄 없음 {logs[-1]}")


def load(arm, s):
    out = ARMS[arm].format(s=s)
    m = last_metrics(out)
    p = json.load(open(f"{out}/planning_nusc.json"))
    for h in ("1s", "2s", "3s", "avg"):
        m[f"L2_{h}"] = p["L2"][h]
        m[f"col_{h}"] = p["obj_box_col"][h]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    V = {arm: [load(arm, s) for s in SEEDS] for arm in ARMS}
    names = [PRIMARY] + [g for g, _ in GUARD] + REPORT
    tab = {}
    for k in names:
        v = {arm: [float(V[arm][i][k]) for i in range(len(SEEDS))] for arm in ARMS}
        tab[k] = dict(values=v, mean={arm: float(np.mean(x)) for arm, x in v.items()},
                      noise=float(max(max(x) - min(x) for x in v.values())))
    pm = tab[PRIMARY]
    d_tld = pm["mean"]["T"] - pm["mean"]["LD"]
    d_tc = pm["mean"]["T"] - pm["mean"]["C"]
    K1 = all(t > l for t, l in zip(pm["values"]["T"], pm["values"]["LD"]))
    K2 = d_tld > pm["noise"]
    worse = []
    for k, hib in GUARD:
        d = tab[k]["mean"]["T"] - tab[k]["mean"]["LD"]
        g = d if hib else -d
        if g < -tab[k]["noise"]:
            worse.append(k)
    K3 = not worse
    K4 = all(t > c for t, c in zip(pm["values"]["T"], pm["values"]["C"])) and d_tc > 0
    checks = {"K1 시드마다 지도(T) > 지도(LD)": K1, "K2 평균 Δ지도(T−LD) > 잡음폭": K2,
              "K3 보호 지표 잡음폭 넘는 악화 없음(LD 대비)": K3, "K4 정제기 몫: 시드마다 T > C, 평균 Δ(T−C) > 0": K4}
    if K1 and K2 and K3 and K4:
        verdict = "유지(keep)"
    elif K1 and K3 and K4:
        verdict = "버림(drop) — 방향은 맞지만 잡음폭 안(관문 R2 와 같은 실패)"
    elif K1 and K2 and K3:
        verdict = "버림(drop) — 이득이 정제기가 아니라 추가 미세 조정에서 옴(T ≤ C)"
    else:
        verdict = "버림(drop)"
    res = dict(rule="docs/nusc_dn_mapdiff_20261130.md §0", metrics=tab, checks=checks, worse_vs_LD=worse,
               delta_map_T_LD=d_tld, delta_map_T_C=d_tc, delta_map_C_LD=pm["mean"]["C"] - pm["mean"]["LD"],
               gap_to_target_T=TARGET_MAP - pm["mean"]["T"], verdict=verdict,
               dirs={arm: [ARMS[arm].format(s=s) for s in SEEDS] for arm in ARMS})
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    for k in names:
        t = tab[k]
        print(f"{k:24s} LD {t['mean']['LD']:.4f}  C {t['mean']['C']:.4f}  T {t['mean']['T']:.4f}  "
              f"Δ(T−LD) {t['mean']['T'] - t['mean']['LD']:+.4f}  Δ(T−C) {t['mean']['T'] - t['mean']['C']:+.4f}  잡음폭 {t['noise']:.4f}")
    for k, v in checks.items():
        print(("통과 " if v else "실패 ") + k)
    print("보호 지표 악화:", worse or "없음")
    print("판정:", verdict)


if __name__ == "__main__":
    main()
