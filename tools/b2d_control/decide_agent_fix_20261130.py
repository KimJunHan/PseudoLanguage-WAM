# 수정(2026-11-30): 새 파일 — B2D 에이전트 수정 선택 판정(사전 등록 docs/b2d_agent_fix_20261130.md §4). CPU, 기록만 읽음.
#   입력: evaluation/b2d_agentfix_sel_<arm>_r<1|2>/custom_cuts_all/ckpt/n8/*.json (arm = base | a | ac).
#   지표(arm·반복마다, 경로 48 개): 평균 DS, SR, 정지 실패 수(Failed - TickRuntime·Agent got blocked), 충돌(차량 + layout) / km(route_length 합).
#   규칙: 반복 잡음 ε = |DS(base_r1) − DS(base_r2)| (집합 평균). 비교 X vs Y(두 반복 평균): Δ = DS(X) − DS(Y).
#         통과 = Δ > ε 이고 Δ > 0 이고 충돌/km(X) ≤ 충돌/km(Y) (두 반복 합).
#         (a) 채택 = a vs base 통과. (a)+(c) 채택 = ac vs base 통과 이고 ac vs a 통과. 둘 다 채택이면 ac, 하나면 그것, 없으면 없음(220 실행 안 함).
#   참고용(판정에 안 씀): 경로 단위 짝 bootstrap 95 % 구간(10,000 회, 시드 20261130).
#   출력: results/b2d_agent_fix_20261130/selection_verdict.json (kept = "a" | "ac" | null, config 경로).
import glob, json, os, sys
import numpy as np

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
EVAL_ROOT = os.environ.get("AGENTFIX_EVAL_ROOT", f"{ROOT}/evaluation")   # 시험용으로만 바꿈
OUT = os.environ.get("AGENTFIX_OUT", f"{ROOT}/results/b2d_agent_fix_20261130/selection_verdict.json")
CFG = {"a": f"{ROOT}/configs/b2d/agent_fix/test_e3_nuim_fix_a.py", "ac": f"{ROOT}/configs/b2d/agent_fix/test_e3_nuim_fix_ac.py"}
STALL = ("Failed - TickRuntime", "Failed - Agent got blocked")
N_EXPECT = 48


def load(arm, rep):
    recs = []
    for f in sorted(glob.glob(f"{EVAL_ROOT}/b2d_agentfix_sel_{arm}_r{rep}/custom_cuts_all/ckpt/n8/*.json")):
        recs += json.load(open(f))["_checkpoint"]["records"]
    by = {r["route_id"]: r for r in recs}
    if len(by) != N_EXPECT:
        raise SystemExit(f"{arm} r{rep}: 경로 {len(by)} != {N_EXPECT} — 미완료면 판정하지 않는다")
    bad = [k for k, r in by.items() if any(m in r["status"] for m in ("Simulation crashed", "Agent crashed", "couldn't be set up", "sensors were invalid")) or r["status"] in ("", "Started")]
    if bad:
        raise SystemExit(f"{arm} r{rep}: 기반시설 실패·미완 기록 {bad} — 판정하지 않는다")
    return by


def stats(by):
    ds = np.array([by[k]["scores"]["score_composed"] for k in sorted(by)])
    col = sum(len(by[k]["infractions"]["collisions_vehicle"]) + len(by[k]["infractions"]["collisions_layout"])
              if isinstance(by[k]["infractions"]["collisions_vehicle"], list) else
              by[k]["infractions"]["collisions_vehicle"] + by[k]["infractions"]["collisions_layout"] for k in by)
    km = sum(by[k]["meta"]["route_length"] for k in by) / 1000.0
    return dict(ds=float(ds.mean()), sr=float(np.mean([by[k]["status"] == "Completed" for k in by])),
                stall=int(sum(by[k]["status"] in STALL for k in by)), collisions=int(col), km=float(km), _ds=ds)


def main():
    S = {(a, r): stats(load(a, r)) for a in ("base", "a", "ac") for r in (1, 2)}
    eps = abs(S[("base", 1)]["ds"] - S[("base", 2)]["ds"])
    def arm(a):
        return dict(ds=(S[(a, 1)]["ds"] + S[(a, 2)]["ds"]) / 2, col_per_km=(S[(a, 1)]["collisions"] + S[(a, 2)]["collisions"]) / (S[(a, 1)]["km"] + S[(a, 2)]["km"]),
                    stall=S[(a, 1)]["stall"] + S[(a, 2)]["stall"], sr=(S[(a, 1)]["sr"] + S[(a, 2)]["sr"]) / 2,
                    per_route=(S[(a, 1)]["_ds"] + S[(a, 2)]["_ds"]) / 2)
    A = {a: arm(a) for a in ("base", "a", "ac")}
    rng = np.random.default_rng(20261130)
    def cmp(x, y):
        d = A[x]["ds"] - A[y]["ds"]
        pd = A[x]["per_route"] - A[y]["per_route"]
        bs = [pd[rng.integers(0, len(pd), len(pd))].mean() for _ in range(10000)]
        ok = d > eps and d > 0 and A[x]["col_per_km"] <= A[y]["col_per_km"]
        return dict(delta_ds=d, eps=eps, col_per_km=(A[x]["col_per_km"], A[y]["col_per_km"]), pass_=bool(ok),
                    bootstrap_ci95=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))))
    c_a, c_ac, c_ac_a = cmp("a", "base"), cmp("ac", "base"), cmp("ac", "a")
    keep_a, keep_ac = c_a["pass_"], c_ac["pass_"] and c_ac_a["pass_"]
    kept = "ac" if keep_ac else ("a" if keep_a else None)
    res = dict(eps=eps, arms={a: {k: v for k, v in A[a].items() if k != "per_route"} for a in A},
               runs={f"{a}_r{r}": {k: v for k, v in S[(a, r)].items() if k != "_ds"} for (a, r) in S},
               a_vs_base=c_a, ac_vs_base=c_ac, ac_vs_a=c_ac_a, kept=kept, config=CFG.get(kept))
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
