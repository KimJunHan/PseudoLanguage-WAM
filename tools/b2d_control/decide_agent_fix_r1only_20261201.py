# 수정(2026-12-01 19시): 새 파일 — 사용자 결정 "마감 12-04, 판정 실행을 r1 한 번으로". 사후 변경 기록 docs/b2d_agent_fix_20261130.md §7.5
#   (a·ac 선택 실행 결과를 보기 전에 작성). 원 도구 decide_agent_fix_20261130.py·v2 는 고치지 않고 load/stats 만 import 한다.
#   원 규칙(§4)과 같은 점: 통과 = Δ > ε 이고 Δ > 0 이고 충돌/km(X) ≤ 충돌/km(Y). (a) 채택 = a 대 base 통과, (a)+(c) 채택 = ac 대 base 통과
#     그리고 ac 대 a 통과. 둘 다면 ac. 48/48 기록·기반시설 실패 없음이 아니면 판정하지 않는다. 중간 판정 탈락 반영(§7.3)도 같다.
#   다른 점(r1 만):
#     - Δ = DS(X r1) − DS(Y r1), 충돌/km 도 r1 만.
#     - ε: 원 규칙의 ε = |DS(base r1) − DS(base r2)| 는 base r2 가 없어 잴 수 없다. 대신 그 값의 사전 기댓값을 고정값으로 쓴다:
#         같은 모델 반복 경로별 ΔDS 표준편차 22.99(results/b2d_agent_fix_20261130/interim_noise.json, 선택 실행과 무관한 GRPO Dev10 반복 20 짝)
#         → 48 경로 평균 차의 표준편차 22.99/√48 = 3.318 → E|·| = 3.318·√(2/π) = 2.647. ε = 2.647 (문턱의 정의·의미는 그대로).
#     - ac 만 남은 경우(a 탈락)의 'ac 대 a' 는 v2 와 같이 P 위 ac r1 − a r1 평균 ΔDS > 0.
#   출력: results/b2d_agent_fix_20261130/selection_verdict.json (원 도구와 같은 kept/config 키 + rule).
import glob, json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_agent_fix_20261130 as D  # noqa: E402

C = os.environ.get("AGENTFIX_CTRL_ROOT", f"{D.ROOT}/results/b2d_agent_fix_20261130")
META = f"{D.ROOT}/results/b2d_agent_fix_20261130/interim_orders_20261201.json"
SD_REPEAT = 22.988356461414117   # interim_noise.json repeat.sd_ds (12-01 10시 기록, 선택 실행 결과 전)
EPS = SD_REPEAT / math.sqrt(D.N_EXPECT) * math.sqrt(2 / math.pi)


def dropped(arm):
    p = f"{C}/interim_selection_{arm}.json"
    return os.path.exists(p) and json.load(open(p))["verdict"] == "drop"


def main():
    nz = json.load(open(f"{C}/interim_noise.json"))["repeat"]["sd_ds"]
    assert abs(nz - SD_REPEAT) < 1e-9, nz
    dr = {a: dropped(a) for a in ("a", "ac")}
    live = [a for a in ("a", "ac") if not dr[a]]
    res = dict(rule="§4 + §7.3 + §7.5(r1 전용, ε = 사전 반복 잡음 기댓값)", eps=EPS, dropped=dr)
    if not live:
        res.update(kept=None, config=None, note="두 갈래 모두 중간 판정 탈락 — 220 안 함")
    else:
        S = {a: D.stats(D.load(a, 1)) for a in ["base"] + live}
        rng = np.random.default_rng(20261130)

        def cmp(x, y):
            d = S[x]["ds"] - S[y]["ds"]
            cx, cy = S[x]["collisions"] / S[x]["km"], S[y]["collisions"] / S[y]["km"]
            pd = S[x]["_ds"] - S[y]["_ds"]
            bs = [pd[rng.integers(0, len(pd), len(pd))].mean() for _ in range(10000)]
            return dict(delta_ds=d, eps=EPS, col_per_km=(cx, cy), pass_=bool(d > EPS and d > 0 and cx <= cy),
                        bootstrap_ci95=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))))
        out = {f"{a}_vs_base": cmp(a, "base") for a in live}
        keep_a = "a" in live and out["a_vs_base"]["pass_"]
        keep_ac = False
        if "ac" in live:
            if "a" in live:
                out["ac_vs_a"] = cmp("ac", "a")
                keep_ac = out["ac_vs_base"]["pass_"] and out["ac_vs_a"]["pass_"]
            else:
                P = json.load(open(META))["selection"]["priority_route_ids"]
                rec = lambda arm: {r["route_id"]: r for f in sorted(glob.glob(f"{D.EVAL_ROOT}/b2d_agentfix_sel_{arm}_r1/custom_cuts_all/ckpt/n8/*.json"))
                                   for r in json.load(open(f))["_checkpoint"]["records"]}
                ac1, a1 = rec("ac"), rec("a")
                miss = [k for k in P if k not in ac1 or k not in a1]
                if miss:
                    raise SystemExit(f"ac 대 a(P) 비교에 기록 없음 {miss} — 판정하지 않는다")
                dP = float(np.mean([ac1[k]["scores"]["score_composed"] - a1[k]["scores"]["score_composed"] for k in P]))
                out["ac_vs_a_on_P"] = dict(delta_ds=dP, pass_=bool(dP > 0))
                keep_ac = out["ac_vs_base"]["pass_"] and dP > 0
        kept = "ac" if keep_ac else ("a" if keep_a else None)
        res.update(runs={f"{a}_r1": {k: v for k, v in S[a].items() if k != "_ds"} for a in S}, **out, kept=kept, config=D.CFG.get(kept))
    json.dump(res, open(D.OUT, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
