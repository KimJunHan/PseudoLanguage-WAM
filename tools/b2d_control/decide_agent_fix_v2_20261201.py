# 수정(2026-12-01): 새 파일 — 선택 판정(§4) + 중간 판정 탈락 반영(사전 등록 docs/b2d_agent_fix_20261130.md §7.3). CPU, 기록만 읽음.
#   원 판정 도구 decide_agent_fix_20261130.py 는 고치지 않고 import 해서 같은 load/stats 를 쓴다.
#   - 탈락 없음: 원 도구 main() 을 그대로 부른다(출력 같음).
#   - a 만 탈락(interim_selection_a.json verdict drop): a r2 는 돌리지 않는다. ac 채택 = (ac 대 base 통과, 원 규칙 — ε = |DS(base r1) − DS(base r2)|)
#       그리고 (우선 집합 P 에서 ac r1 − a r1 짝 평균 ΔDS > 0). 원 규칙의 'ac 대 a' 를 a 의 기록이 있는 P 로 대신한다.
#   - ac 만 탈락: a 채택 = a 대 base 통과(원 규칙). ac 대 a 비교는 없다.
#   - 둘 다 탈락: 채택 없음(220 안 함). base r2 는 필요 없다.
#   출력: results/b2d_agent_fix_20261130/selection_verdict.json (원 도구와 같은 kept/config 키 + dropped).
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide_agent_fix_20261130 as D  # noqa: E402

C = os.environ.get("AGENTFIX_CTRL_ROOT", f"{D.ROOT}/results/b2d_agent_fix_20261130")
META = f"{D.ROOT}/results/b2d_agent_fix_20261130/interim_orders_20261201.json"


def dropped(arm):
    p = f"{C}/interim_selection_{arm}.json"
    return os.path.exists(p) and json.load(open(p))["verdict"] == "drop"


def main():
    dr = {a: dropped(a) for a in ("a", "ac")}
    if not any(dr.values()):
        D.main(); return
    res = dict(dropped=dr, rule="§7.3 탈락 반영")
    if all(dr.values()):
        res.update(kept=None, config=None, note="두 갈래 모두 중간 판정 탈락 — 220 안 함")
    else:
        live = "ac" if dr["a"] else "a"
        S = {(a, r): D.stats(D.load(a, r)) for (a, r) in (("base", 1), ("base", 2), (live, 1), (live, 2))}
        eps = abs(S[("base", 1)]["ds"] - S[("base", 2)]["ds"])
        def arm(a):
            return dict(ds=(S[(a, 1)]["ds"] + S[(a, 2)]["ds"]) / 2,
                        col_per_km=(S[(a, 1)]["collisions"] + S[(a, 2)]["collisions"]) / (S[(a, 1)]["km"] + S[(a, 2)]["km"]),
                        stall=S[(a, 1)]["stall"] + S[(a, 2)]["stall"], sr=(S[(a, 1)]["sr"] + S[(a, 2)]["sr"]) / 2)
        A = {a: arm(a) for a in ("base", live)}
        d = A[live]["ds"] - A["base"]["ds"]
        ok = d > eps and d > 0 and A[live]["col_per_km"] <= A["base"]["col_per_km"]
        res.update(eps=eps, arms=A, runs={f"{a}_r{r}": {k: v for k, v in S[(a, r)].items() if k != "_ds"} for (a, r) in S},
                   **{f"{live}_vs_base": dict(delta_ds=d, eps=eps, pass_=bool(ok))})
        if live == "ac":
            P = json.load(open(META))["selection"]["priority_route_ids"]
            ac1 = {r["route_id"]: r for f in sorted(__import__("glob").glob(f"{D.EVAL_ROOT}/b2d_agentfix_sel_ac_r1/custom_cuts_all/ckpt/n8/*.json"))
                   for r in json.load(open(f))["_checkpoint"]["records"]}
            a1 = {r["route_id"]: r for f in sorted(__import__("glob").glob(f"{D.EVAL_ROOT}/b2d_agentfix_sel_a_r1/custom_cuts_all/ckpt/n8/*.json"))
                  for r in json.load(open(f))["_checkpoint"]["records"]}
            miss = [k for k in P if k not in ac1 or k not in a1]
            if miss:
                raise SystemExit(f"ac 대 a(P) 비교에 기록 없음 {miss} — 판정하지 않는다")
            dP = float(np.mean([ac1[k]["scores"]["score_composed"] - a1[k]["scores"]["score_composed"] for k in P]))
            res["ac_vs_a_on_P"] = dict(delta_ds=dP, pass_=bool(dP > 0))
            ok = ok and dP > 0
        res.update(kept=live if ok else None, config=D.CFG.get(live) if ok else None)
    json.dump(res, open(D.OUT, "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
