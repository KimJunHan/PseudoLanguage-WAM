# 수정(2026-11-26): 사용자 지시 "DN 관문" — 판정(새 파일, CPU). 규칙은 docs/nusc_dn_gate_20261126.md §4 에 측정 전 고정.
#   입력: results/nusc_dn_gate_20261126/eval_{off,on}_s{0,1}/{summary.json,metrics.json}(tools/nusc_trainsub_eval.py eval 출력)
#   출력: results/nusc_dn_gate_20261126/verdict.json + 화면 표
import json
import os
import sys

ROOT = "results/nusc_dn_gate_20261126"
SEEDS = (0, 1)
# (이름, 읽는 곳, 키, 높을수록 좋은가)
METRICS = [
    ("NDS", "summary", "NDS", True), ("mAP", "summary", "det_mAP", True),
    ("map_mAP", "summary", "map_mAP", True), ("AMOTA", "summary", "AMOTA", True), ("AMOTA_raw", "summary", "AMOTA_raw", True),
    ("mATE", "metrics", "mATE", False), ("mASE", "metrics", "mASE", False), ("mAOE", "metrics", "mAOE", False),
    ("mAVE", "metrics", "mAVE", False), ("mAAE", "metrics", "mAAE", False),
    ("IDS", "metrics", "tracking/ids", False),
]
NDS_MIN_GAIN = 0.005


def load(arm, s):
    d = os.path.join(ROOT, f"eval_{arm}_s{s}")
    sm = json.load(open(os.path.join(d, "summary.json")))
    mt = json.load(open(os.path.join(d, "metrics.json")))
    out = {}
    for name, src, key, _ in METRICS:
        out[name] = float((sm if src == "summary" else mt)[key])
    out["_ckpt"] = sm.get("checkpoint")
    return out


def main():
    try:
        R = {(a, s): load(a, s) for a in ("off", "on") for s in SEEDS}
    except FileNotFoundError as e:
        sys.exit(f"평가 결과 없음: {e}")
    rows, fails, notes = [], [], []
    res = {}
    for name, _, _, hib in METRICS:
        off = [R[("off", s)][name] for s in SEEDS]
        on = [R[("on", s)][name] for s in SEEDS]
        d_mean = (sum(on) - sum(off)) / len(SEEDS)
        good = d_mean if hib else -d_mean                       # + = DN 이 좋음
        paired = [(on[i] - off[i]) * (1 if hib else -1) for i in range(len(SEEDS))]
        noise = max(abs(off[0] - off[1]), abs(on[0] - on[1]))   # 시드 간 차(같은 갈래) — 잡음 폭
        res[name] = dict(off=off, on=on, delta=d_mean, good=good, paired_good=paired, noise=noise)
        rows.append(f"{name:10s} 끔 {off[0]:.4f}/{off[1]:.4f}  켬 {on[0]:.4f}/{on[1]:.4f}  Δ(켬−끔) {d_mean:+.4f}  잡음폭 {noise:.4f}")
    # 규칙(§4)
    r = res
    c1 = r["NDS"]["delta"] >= NDS_MIN_GAIN
    c2 = r["NDS"]["good"] > r["NDS"]["noise"]
    c3 = all(p > 0 for p in r["NDS"]["paired_good"])
    c4 = r["mAP"]["delta"] >= 0
    worse = [n for n, _, _, _ in METRICS if n not in ("NDS",) and r[n]["good"] < -r[n]["noise"]]
    c5 = not worse
    checks = {"R1 ΔNDS ≥ +0.005": c1, "R2 ΔNDS > 잡음폭": c2, "R3 두 시드 모두 NDS 개선": c3, "R4 ΔmAP ≥ 0": c4,
              "R5 다른 지표 잡음폭 넘는 악화 없음": c5}
    passed = all(checks.values())
    out = dict(rule="docs/nusc_dn_gate_20261126.md §4", metrics=res, checks=checks, worse_beyond_noise=worse,
               verdict="통과" if passed else "불통과", ckpts={f"{a}_s{s}": R[(a, s)]["_ckpt"] for (a, s) in R})
    json.dump(out, open(os.path.join(ROOT, "verdict.json"), "w"), ensure_ascii=False, indent=1)
    print("\n".join(rows))
    for k, v in checks.items():
        print(("통과 " if v else "실패 ") + k)
    if worse:
        print("잡음폭 넘게 나빠진 지표:", worse)
    print("판정:", out["verdict"])


if __name__ == "__main__":
    main()
