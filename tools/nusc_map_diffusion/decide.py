# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산 정제 관문" — 판정(새 파일, CPU). 규칙 docs/nusc_map_lang_diffusion_20261126.md §4(측정 전 고정).
#   입력: 끔 = results/nusc_dn_gate_20261126/eval_off_s{0,1}, L·M = results/nusc_map_lang_diffusion_20261126/eval_{lang,mask}_s{0,1}
#         ({summary.json, metrics.json}, tools/nusc_trainsub_eval.py eval 출력)
#   출력: results/nusc_map_lang_diffusion_20261126/verdict.json + 화면 표
import json
import os
import sys

ROOT = "results/nusc_map_lang_diffusion_20261126"
DIRS = {"off": "results/nusc_dn_gate_20261126/eval_off_s{s}", "lang": ROOT + "/eval_lang_s{s}", "mask": ROOT + "/eval_mask_s{s}"}
SEEDS = (0, 1)
METRICS = [
    ("map_mAP", "summary", "map_mAP", True),
    ("ped_crossing", "summary", "ped_crossing", True), ("divider", "summary", "divider", True), ("boundary", "summary", "boundary", True),
    ("NDS", "summary", "NDS", True), ("mAP", "summary", "det_mAP", True),
    ("AMOTA", "summary", "AMOTA", True), ("AMOTA_raw", "summary", "AMOTA_raw", True),
    ("mATE", "metrics", "mATE", False), ("mASE", "metrics", "mASE", False), ("mAOE", "metrics", "mAOE", False),
    ("mAVE", "metrics", "mAVE", False), ("mAAE", "metrics", "mAAE", False),
    ("IDS", "metrics", "tracking/ids", False),
]
R4_METRICS = ("mAP", "NDS", "AMOTA", "AMOTA_raw", "mATE", "mASE", "mAOE", "mAVE", "mAAE", "IDS")
MIN_GAIN = 0.005


def load(arm, s):
    d = DIRS[arm].format(s=s)
    sm = json.load(open(os.path.join(d, "summary.json")))
    mt = json.load(open(os.path.join(d, "metrics.json")))
    out = {n: float((sm if src == "summary" else mt)[k]) for n, src, k, _ in METRICS}
    out["_ckpt"] = sm.get("checkpoint")
    return out


def rules(R, arm, res):
    """arm(L 또는 M) 대 끔의 R1–R4."""
    m = res["map_mAP"]
    d = m["mean"][arm] - m["mean"]["off"]
    paired = [R[(arm, s)]["map_mAP"] - R[("off", s)]["map_mAP"] for s in SEEDS]
    worse = []
    for n in R4_METRICS:
        g = (res[n]["mean"][arm] - res[n]["mean"]["off"]) * (1 if res[n]["hib"] else -1)
        if g < -res[n]["noise"]:
            worse.append(n)
    return {"R1 Δ지도 ≥ +0.005": d >= MIN_GAIN, "R2 Δ지도 > 잡음폭": d > m["noise"],
            "R3 시드마다 지도 개선": all(p > 0 for p in paired), "R4 다른 지표 잡음폭 넘는 악화 없음": not worse}, d, paired, worse


def main():
    try:
        R = {(a, s): load(a, s) for a in DIRS for s in SEEDS}
    except FileNotFoundError as e:
        sys.exit(f"평가 결과 없음: {e}")
    res, rows = {}, []
    for n, _, _, hib in METRICS:
        v = {a: [R[(a, s)][n] for s in SEEDS] for a in DIRS}
        mean = {a: sum(x) / len(x) for a, x in v.items()}
        noise = max(abs(x[0] - x[1]) for x in v.values())
        res[n] = dict(values=v, mean=mean, noise=noise, hib=hib)
        rows.append(f"{n:12s} " + "  ".join(f"{a} {v[a][0]:.4f}/{v[a][1]:.4f}" for a in DIRS)
                    + f"  Δ(L−off) {mean['lang'] - mean['off']:+.4f}  Δ(L−M) {mean['lang'] - mean['mask']:+.4f}  잡음폭 {noise:.4f}")
    cL, dL, pL, wL = rules(R, "lang", res)
    cM, dM, pM, wM = rules(R, "mask", res)
    lm = [R[("lang", s)]["map_mAP"] - R[("mask", s)]["map_mAP"] for s in SEEDS]
    r5 = (res["map_mAP"]["mean"]["lang"] - res["map_mAP"]["mean"]["mask"]) > 0 and all(x > 0 for x in lm)
    checksL = dict(cL); checksL["R5 언어 몫 Δ지도(L−M) > 0, 시드마다 L > M"] = r5
    if all(checksL.values()):
        verdict = "언어 조건 확산 통과"
    elif all(cL.values()) or all(cM.values()):
        verdict = "확산만 통과(언어 기여 주장 안 함)"
    else:
        verdict = "불통과"
    out = dict(rule="docs/nusc_map_lang_diffusion_20261126.md §4", metrics=res, checks_lang=checksL, checks_mask_vs_off=cM,
               delta_map_lang_off=dL, paired_lang_off=pL, delta_map_mask_off=dM, paired_mask_off=pM, paired_lang_mask=lm,
               worse_lang=wL, worse_mask=wM, verdict=verdict, ckpts={f"{a}_s{s}": R[(a, s)]["_ckpt"] for (a, s) in R})
    json.dump(out, open(os.path.join(ROOT, "verdict.json"), "w"), ensure_ascii=False, indent=1)
    print("\n".join(rows))
    for k, v in checksL.items():
        print(("통과 " if v else "실패 ") + "[L] " + k)
    for k, v in cM.items():
        print(("통과 " if v else "실패 ") + "[M] " + k)
    print("판정:", verdict)


if __name__ == "__main__":
    main()
