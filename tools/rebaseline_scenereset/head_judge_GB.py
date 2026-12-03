# 수정(2026-12-03): 새 파일 — 사용자 결정(12-03 ~18시, 교사 섞기·끔 군을 모든 과정에서 제외)에 따른 재기준용 머리 판정.
#   tools/nusc_teacher_rerank/head.py cmd_judge 와 같은 계산에서 S·O 군을 뺐다: 머리 G vs 머리 없는 배포 선택 B 만.
#   규칙 = 원 등록 §7.4 의 1(효과: 세 시드 ΔL2(G−B) ≤ −0.010 & Δcol ≤ +0.02%p)과 3(장면 부트스트랩 99.17 백분위 < 0, B 대비만).
#   원 규칙 2(귀속, G−S·G−O)는 군 제외로 판정하지 않는다. val 1 회(judge_GB.json 이 있으면 중지).
#   수정(2026-12-03 19:4x): 사용자 지시 "3시드 절대하지마라 한번만" — 시드 0 단일 실행 + 장면 부트스트랩으로 판정(SEEDS).
import json
import os
import sys
import time

import numpy as np

SEEDS = (0,)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
if not os.environ.get("RERANK_W", "").rstrip("/").endswith("rebaseline_scenereset_20261203/rerank"):
    raise SystemExit("RERANK_W 를 재기준 폴더로")
from tools.nusc_teacher_rerank import head as H  # noqa: E402


def main():
    W = H.W; jp = os.path.join(W, "judge_GB.json")
    if os.path.exists(jp):
        raise SystemExit("judge_GB.json 이 이미 있다 — val 판정은 1 회")
    R = dict(seeds={}); per = {}
    z0 = H.load(0, "val"); ev0 = z0["ev"]
    for s in SEEDS:
        zv = H.load(s, "val"); ev = zv["ev"]; L2, COL = zv["L2"][ev], zv["COL"][ev]
        if not (ev == ev0).all() or not (zv["tokens"] == z0["tokens"]).all():
            raise RuntimeError("시드마다 val 평가 표본이 다르다")
        dep = zv["sel_dep"][ev]; ar = np.arange(int(ev.sum()))
        r = dict(B=dict(zip(("L2", "col"), H.metrics(L2, COL, dep))))
        per.setdefault("B", []).append((L2[ar, dep] * H.WT).sum(1))
        f = np.load(os.path.join(W, f"final_s{s}_G.npz"))
        assert (f["tokens"] == zv["tokens"]).all()
        sel = (f["l2hat"] + float(f["mu"]) * f["pcol"]).argmin(1)[ev]
        l2, col = H.metrics(L2, COL, sel)
        r["G"] = dict(L2=l2, col=col, mu=float(f["mu"]), lr=float(f["lr"]), ep=int(f["ep"]), gate=float(f["gate"]), changed=float((sel != dep).mean()))
        per.setdefault("G", []).append((L2[ar, sel] * H.WT).sum(1))
        R["seeds"][f"s{s}"] = r
        print(f"[s{s}] " + json.dumps(r), flush=True)
    scene = z0["scene"][ev0]
    g = lambda a, m: np.array([R["seeds"][f"s{s}"][a][m] for s in SEEDS])
    dB, dBc = g("G", "L2") - g("B", "L2"), g("G", "col") - g("B", "col")
    sc = np.unique(scene); rows = {c: np.where(scene == c)[0] for c in sc}
    rng = np.random.default_rng(0)
    dv = np.mean([per["G"][i] - per["B"][i] for i in range(len(SEEDS))], 0)
    sums = np.array([dv[rows[c]].sum() for c in sc]); cnt = np.array([len(rows[c]) for c in sc])
    bs = [sums[k].sum() / cnt[k].sum() for k in (rng.integers(0, len(sc), len(sc)) for _ in range(10000))]
    P = dict(B=dict(mean=float(dv.mean()), p99_17=float(np.percentile(bs, 100 - 0.8333)), p0_83=float(np.percentile(bs, 0.8333))))
    c1 = bool((dB <= -0.010).all() and (dBc <= 0.0002).all()); c3 = bool(P["B"]["p99_17"] < 0)
    R.update(dL2_G_B=dB.tolist(), dcol_G_B_pctpt=(100 * dBc).tolist(), boot=P, c1_effect=c1, c3_noise=c3, PASS=bool(c1 and c3),
             rule="원 §7.4 의 1·3(B 대비)만, 시드 0 단일(사용자 19:4x); 2(귀속 G−S·G−O)는 사용자 결정(12-03 ~18시)으로 군 제외", time=time.strftime("%F %T"))
    json.dump(R, open(jp, "w"), indent=1)
    print(f"ΔL2 G−B {dB.round(4)} Δcol {(100 * dBc).round(4)}%p | boot {json.dumps(P)} → 효과 {c1} 잡음 {c3} → {'PASS' if R['PASS'] else 'FAIL'}", flush=True)


if __name__ == "__main__":
    main()
