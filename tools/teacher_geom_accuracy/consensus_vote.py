# 수정(2026-12-01): 사용자 지시 "1 단계 — 다수결 합의" — 새 파일(CPU). 규칙 = docs/teacher_geom_accuracy_20261201.md §4.1(사전 등록).
"""표집 답 N 개 → 공간 군집 → 다수결로 남긴 칸만 교사 물체로 쓴다.
군집(결정적): 물체마다 지지도 = 같은 클래스 물체가 R(2.0 m) 안에 있는 서로 다른 답 수(자기 포함). 지지도 내림차순(같으면 거리·답 번호)으로
  씨앗을 잡고, 아직 안 쓴 다른 답마다 씨앗과 같은 클래스·R 안 최근접 물체 1 개를 붙인다. 크기 ≥ ceil(τ·N) 인 군집만 남긴다.
  위치 = 구성원 x,y 중앙값, 속도 = 구성원 속도 벡터 성분별 중앙값(운동 na 제외), 이동 = 구성원 다수결.
모드:
  --select : S 에서 격자 N ∈ {4, 8, 16}(답 k < N 만) × τ ∈ {0.25, 0.375, 0.5, 0.625, 0.75} 를 채점 → 사전 등록 목적함수로 하나 고름 → select.json
  --judge  : select.json 의 (N, τ) 하나를 E 에 한 번 적용 → 탐욕 답(현 교사 캐시)과 짝 비교, 판정 → judge.json
  --control: (보고만) E 에서 답 N−1 개를 다른 장면 표본의 답으로 바꾼 투표 — 지지도가 영상 근거에서 오는지 점검.
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tga_common as G  # noqa: E402

R = 2.0
NS = (4, 8, 16)
TAUS = (0.25, 0.375, 0.5, 0.625, 0.75)


def load_samples(paths, tokens):
    import common_v2 as C2
    tokens = set(tokens); out = defaultdict(dict); bad = 0
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if r["token"] not in tokens:
                continue
            try:
                objs = G.v2_objects(C2.parse_answer(r["gen_text"])["objects"])
            except ValueError:
                objs = []; bad += 1   # 문법 제약 생성이라 0 이어야 함 — 개수 보고(빈 답으로 채점, 버리지 않음)
            out[r["token"]][r["k"]] = objs
    return out, bad


def vote(answers, N, tau):
    """answers: list(len N) of list(obj). 반환 합의 물체 목록."""
    items = [(k, i, o) for k, objs in enumerate(answers[:N]) for i, o in enumerate(objs)]
    if not items:
        return []
    P = np.array([[o["x"], o["y"]] for _, _, o in items]); C = np.array([o["cls"] for _, _, o in items]); K = np.array([k for k, _, _ in items])
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    near = (D <= R) & (C[:, None] == C[None, :])
    support = np.array([len(set(K[near[i]])) for i in range(len(items))])
    order = sorted(range(len(items)), key=lambda i: (-support[i], float(np.hypot(*P[i])), int(K[i])))
    used = np.zeros(len(items), bool); need = math.ceil(tau * N - 1e-9); out = []
    for s in order:
        if used[s]:
            continue
        grp = [s]; used[s] = True
        for k in range(N):
            if k == K[s]:
                continue
            cand = [j for j in np.nonzero(near[s] & (K == k) & ~used)[0]]
            if cand:
                j = min(cand, key=lambda j: D[s, j]); grp.append(j); used[j] = True
        if len(grp) < need:
            continue
        objs = [items[g][2] for g in grp]
        vs = np.array([o["v"] for o in objs if o["v"] is not None])
        mv = [o["moving"] for o in objs if o["moving"] is not None]
        out.append(dict(cls=C[s], x=float(np.median(P[grp, 0])), y=float(np.median(P[grp, 1])),
                        v=None if len(vs) == 0 else (float(np.median(vs[:, 0])), float(np.median(vs[:, 1]))),
                        moving=None if not mv else bool(sum(mv) * 2 > len(mv)), support=len(grp)))
    return out


def score(teacher, toks, ctx):
    rt, rg = G.evaluate(teacher, toks, *ctx)
    return G.summarize(rt, rg)["all"], rt, rg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--mode", choices=["select", "judge", "control"], required=True)
    a = ap.parse_args()
    out_dir = os.path.join(G.OUT, "consensus"); os.makedirs(out_dir, exist_ok=True)
    sets = G.load_sets(); infos = G.load_infos(); by = {i["token"]: i for i in infos}
    conds = G.scene_conditions()
    toks = sets["S"] if a.mode == "select" else sets["E"]
    lab8 = G.label8(toks); ctx = (by, lab8, conds)
    samp, bad = load_samples(a.samples, toks)
    if set(samp) != set(toks) or any(len(samp[t]) < max(NS) for t in toks):
        raise RuntimeError(f"표집 답 부족: 표본 {len(samp)}/{len(toks)}")
    greedy = G.load_current_teacher_train(toks)
    g_sum, g_rt, g_rg = score(greedy, toks, ctx)
    if a.mode == "select":
        grid = []
        for N in NS:
            for tau in TAUS:
                te = {t: vote([samp[t][k] for k in range(N)], N, tau) for t in toks}
                s, _, _ = score(te, toks, ctx)
                grid.append(dict(N=N, tau=tau, prec2=s["prec2"][0], rec8_2=s["rec8_2"][0], dr_abs=s["dr_abs_2m"][0], n_teacher=s["n_teacher"],
                                 ave=s.get("ave", [None])[0]))
                print(json.dumps(grid[-1]), flush=True)
        base_rec = g_sum["rec8_2"][0]
        ok = [g for g in grid if g["rec8_2"] >= base_rec]
        rule = "max prec2 s.t. rec8_2 >= greedy (tie: smaller dr_abs, then smaller N)"
        if not ok:
            ok = [g for g in grid if g["rec8_2"] >= base_rec - 0.02]
            rule = "fallback: max prec2 s.t. rec8_2 >= greedy - 0.02"
        sel = max(ok, key=lambda g: (round(g["prec2"], 6), -g["dr_abs"], -g["N"])) if ok else None
        res = dict(set="S", n=len(toks), greedy=dict(prec2=g_sum["prec2"][0], rec8_2=base_rec, dr_abs=g_sum["dr_abs_2m"][0]),
                   grid=grid, rule=rule, selected=sel, parse_bad=bad)
        json.dump(res, open(os.path.join(out_dir, "select.json"), "w"), indent=1)
        print("선택", json.dumps(sel))
        return
    sel = json.load(open(os.path.join(out_dir, "select.json")))["selected"]
    if sel is None:
        raise SystemExit("S 에서 고른 설정 없음 — 1 단계 불통과로 기록")
    N, tau = sel["N"], sel["tau"]
    if a.mode == "control":
        E = toks; n = len(E); te = {}
        for i, t in enumerate(E):
            ans = [samp[t][0]]; s = 0
            while len(ans) < N:
                j = (i + 1 + s * 37) % n; s += 1
                if by[E[j]]["scene_token"] != by[t]["scene_token"]:
                    ans.append(samp[E[j]][len(ans)])
            te[t] = vote(ans, N, tau)
        c_sum, _, _ = score(te, toks, ctx)
        json.dump(dict(N=N, tau=tau, control=c_sum, greedy=g_sum), open(os.path.join(out_dir, "control.json"), "w"), indent=1)
        print(json.dumps(dict(prec2=c_sum["prec2"], rec8_2=c_sum["rec8_2"])))
        return
    te = {t: vote([samp[t][k] for k in range(N)], N, tau) for t in toks}
    c_sum, c_rt, c_rg = score(te, toks, ctx)
    import pandas as pd

    def per_sample(rt, rg):
        t = pd.DataFrame(rt); g = pd.DataFrame(rg)
        a1 = t.groupby("token").agg(prec_num=("m2", "sum"), prec_den=("m2", "size"))
        g8 = g[g.in8]
        a2 = g8.groupby("token").agg(rec_num=("ok2", "sum"), rec_den=("ok2", "size"))
        d = a1.join(a2, how="outer").fillna(0)
        d["scene"] = [by[x]["scene_token"] for x in d.index]
        return d
    ga, ca = per_sample(g_rt, g_rg), per_sample(c_rt, c_rg)
    dprec = G.paired_ratio_delta(ga, ca, "prec"); drec = G.paired_ratio_delta(ga, ca, "rec")
    ddr = G.paired_delta(g_rg, c_rg, key="dr")
    dave = G.paired_delta(g_rg, c_rg, key="ave"); dave_m = G.paired_delta(g_rg, c_rg, key="ave", moving=True)
    P1 = dprec["delta"] >= 0.05 and dprec["ci"][0] > 0
    P2 = drec["ci"][0] >= -0.02
    P3 = ddr.get("ci", [0, 0])[1] <= 0.05
    res = dict(set="E", n=len(toks), N=N, tau=tau, greedy=g_sum, consensus=c_sum, d_prec2=dprec, d_rec8_2=drec, d_dr_abs_common=ddr,
               d_ave_common=dave, d_ave_moving_common=dave_m,
               verdict=dict(P1_prec=P1, P2_recall_noninferior=P2, P3_range_not_worse=P3, PASS=bool(P1 and P2 and P3)), parse_bad=bad)
    json.dump(res, open(os.path.join(out_dir, "judge.json"), "w"), indent=1, default=float)
    print(json.dumps(res["verdict"]), json.dumps(dict(dprec=dprec, drec=drec, ddr=ddr, dave=dave, dave_m=dave_m), default=float))


if __name__ == "__main__":
    main()
