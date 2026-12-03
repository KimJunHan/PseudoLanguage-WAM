# 수정(2026-12-03): 새 파일 — T24 폐쇄 루프 판정(사전 등록 docs/b2d_improve_prereg_20261203.md §4). CPU, 기록만 읽음, 판정은 한 번만 쓴다.
#   갈래 = b2d_t24_{base,s1,s1l1,l1tG,l1tO}_r1 (같은 24 조각, GPU1, 교사 폴드 A, r1). 다섯 갈래 모두 24/24 최종 기록일 때만 판정.
#   채택 사슬: cur = base. s1, s1l1 순서로 "갈래 − cur" 짝 비교가 ΔDS > ε24 ∧ ΔSR ≥ 0 ∧ 충돌/km(갈래) ≤ cur 이면 cur = 갈래.
#   l1tG: 같은 규칙(대 cur) ∧ 교사 귀속(l1tG − l1tO: 평균 ΔDS > 0 ∧ 부트스트랩 95 % 하한 > 0 ∧ 충돌/km(G) ≤ O)이면 cur = l1tG(기여).
#   수정(2026-12-03 18시, 사용자 결정): l1tO 제외 — 네 갈래(base, s1, s1l1, l1tG). l1tG 는 교사 귀속 없이 위 수정 채택 규칙(대 cur)만 적용.
#   cur 가 220 최종 후보 묶음이다. 사후 문턱 완화 없음.
import json, math, os, sys
import numpy as np

R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
sys.path.insert(0, f"{R}/tools/b2d_control")
import interim_check_20261201 as I  # noqa: E402
from judge_fl_20261202 import col  # noqa: E402

E = os.environ.get("T24_EVAL_ROOT", f"{R}/evaluation")
OUT = os.environ.get("T24_OUT", f"{R}/results/b2d_improve_20261203/t24/verdict.json")
N = 24
EPS = 22.99 / math.sqrt(N) * math.sqrt(2 / math.pi)   # 3.744
ARMS = ["base", "s1", "s1l1", "l1tG"]   # 수정(2026-12-03 18시): 사용자 결정 — l1tO(교사 끔) 갈래 없음, L1-T 는 l1tG 대 채택 선행 묶음(같은 수정 채택 규칙)만


def pair(a, b, K):
    dd = [I.ds(a[k]) - I.ds(b[k]) for k in K]
    km_a = sum(a[k]["meta"]["route_length"] for k in K) / 1000.0; km_b = sum(b[k]["meta"]["route_length"] for k in K) / 1000.0
    cpk = (sum(col(a[k]) for k in K) / km_a, sum(col(b[k]) for k in K) / km_b)
    return dict(delta_ds=float(np.mean(dd)), delta_sr=float(np.mean([I.sr(a[k]) for k in K]) - np.mean([I.sr(b[k]) for k in K])),
                delta_stall=int(sum(I.stall(a[k]) for k in K) - sum(I.stall(b[k]) for k in K)), col_per_km=cpk,
                ci95=I.boot(dd))


def main():
    if os.path.exists(OUT):
        print("이미 판정됨"); print(open(OUT).read()); return 0
    rec = {a: I.load(f"{E}/b2d_t24_{a}_r1/custom_cuts_t24/ckpt/n8/*.json") for a in ARMS}
    K = sorted(rec["base"])
    if len(K) != N:
        print(f"base {len(K)}/{N}"); return 10
    miss = {a: [k for k in K if not I.final(rec[a].get(k))] for a in ARMS}
    if any(miss.values()):
        print("미완:", {a: len(v) for a, v in miss.items()}); return 10
    res = dict(eps24=EPS, K=N, steps=[], ds={a: float(np.mean([I.ds(rec[a][k]) for k in K])) for a in ARMS},
               sr={a: float(np.mean([I.sr(rec[a][k]) for k in K])) for a in ARMS})
    cur = "base"
    for a in ("s1", "s1l1", "l1tG"):
        p = pair(rec[a], rec[cur], K)
        ok = p["delta_ds"] > EPS and p["delta_sr"] >= 0 and p["col_per_km"][0] <= p["col_per_km"][1]
        st = dict(arm=a, vs=cur, **p, pass_fix_rule=bool(ok))
        st["adopt"] = bool(ok); res["steps"].append(st)
        if ok:
            cur = a
    res["final_bundle"] = cur
    res["per_route"] = {k: {a: [I.ds(rec[a][k]), rec[a][k]["status"]] for a in ARMS} for k in K}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "per_route"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
