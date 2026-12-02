# 수정(2026-12-02): 새 파일 — B2D 선택 실행 F'+L 갈래 판정(사전 등록 docs/b2d_fl_selection_20261202.md §4). CPU, 기록만 읽음.
#   갈래 fl = GRPO 횡 항 v2 EMA + rescore 'others'(클래스 8) 제외(config test_e3_nuim_fix_a.py, 오프셋 0.384 유지).
#   대조 = sel_base_r1(GRPO full_s0 EMA + test_e3_nuim.py). 같은 48 학습 경로 조각, 교사 폴드 A, GPU1, r1.
#   interim : 우선 집합 P(18, interim_orders_20261201.json)가 양쪽 모두 최종 기록이면 판정. 탈락 = 평균 ΔDS ≤ 0 그리고 Δ정지 ≥ 0.
#   final   : 48/48 최종 기록이면 판정. 채택 = ΔDS > ε(2.647) 그리고 ΔSR ≥ 0 그리고 충돌(차량+배치물+보행자)/km(fl) ≤ base.
#   판정 json 은 한 번만 쓴다(있으면 다시 쓰지 않음). 종료 코드 0 = 판정함, 10 = 아직 판정 불가, 2 = 오류.
import argparse, json, math, os, sys
import numpy as np

R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
sys.path.insert(0, f"{R}/tools/b2d_control")
import interim_check_20261201 as I  # noqa: E402  (load·final·ds·stall·sr·boot 재사용, 원 파일 무변경)

E = os.environ.get("FL_EVAL_ROOT", f"{R}/evaluation")    # 시험용으로만 바꿈
OUTD = os.environ.get("FL_OUT", f"{R}/results/b2d_fl_20261202")
META = f"{R}/results/b2d_agent_fix_20261130/interim_orders_20261201.json"
N_EXPECT = 48
EPS = 22.99 / math.sqrt(N_EXPECT) * math.sqrt(2 / math.pi)   # 2.647 — decide_agent_fix_r1only_20261201.py 와 같은 값
BASE_RUN, ARM_RUN = "b2d_agentfix_sel_base_r1", "b2d_agentfix_sel_fl_r1"


def col(r):
    n = 0
    for k in ("collisions_vehicle", "collisions_layout", "collisions_pedestrian"):
        v = r["infractions"].get(k, [])
        n += len(v) if isinstance(v, list) else int(v)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["interim", "final"])
    a = ap.parse_args()
    os.makedirs(OUTD, exist_ok=True)
    out = f"{OUTD}/{a.mode}_verdict.json"
    if os.path.exists(out):
        print(f"이미 판정됨: {out}"); print(open(out).read()); return 0
    if not os.path.exists(f"{E}/{BASE_RUN}/custom_cuts_all/DONE"):
        print("sel_base_r1 DONE 없음 — 판정 안 함"); return 10
    base = I.load(f"{E}/{BASE_RUN}/custom_cuts_all/ckpt/n8/*.json")
    arm = I.load(f"{E}/{ARM_RUN}/custom_cuts_all/ckpt/n8/*.json")
    if a.mode == "interim":
        K = json.load(open(META))["selection"]["priority_route_ids"]
    else:
        K = sorted(base)
        if len(K) != N_EXPECT:
            print(f"base 경로 {len(K)} != {N_EXPECT}"); return 2
    miss = [k for k in K if not I.final(arm.get(k)) or not I.final(base.get(k))]
    if miss:
        print(f"{a.mode}: {len(K) - len(miss)}/{len(K)} 기록 — 판정 안 함"); return 10
    dd = [I.ds(arm[k]) - I.ds(base[k]) for k in K]
    dsr = float(np.mean([I.sr(arm[k]) for k in K]) - np.mean([I.sr(base[k]) for k in K]))
    dst = int(sum(I.stall(arm[k]) for k in K) - sum(I.stall(base[k]) for k in K))
    km_a = sum(arm[k]["meta"]["route_length"] for k in K) / 1000.0
    km_b = sum(base[k]["meta"]["route_length"] for k in K) / 1000.0
    cpk_a, cpk_b = sum(col(arm[k]) for k in K) / km_a, sum(col(base[k]) for k in K) / km_b
    d = float(np.mean(dd))
    if a.mode == "interim":
        verdict = "drop" if (d <= 0 and dst >= 0) else "continue"
        rule = "drop iff mean ΔDS <= 0 and Δstall >= 0 (fl r1 − base r1 on P18)"
    else:
        verdict = "adopt" if (d > EPS and d > 0 and dsr >= 0 and cpk_a <= cpk_b) else "reject"
        rule = "adopt iff ΔDS > eps(2.647) and ΔSR >= 0 and collisions(veh+layout+ped)/km(fl) <= base"
    res = dict(mode=a.mode, K=len(K), delta_ds=d, eps=EPS, delta_sr=dsr, delta_stall=dst,
               ds_fl=float(np.mean([I.ds(arm[k]) for k in K])), ds_base=float(np.mean([I.ds(base[k]) for k in K])),
               sr_fl=float(np.mean([I.sr(arm[k]) for k in K])), sr_base=float(np.mean([I.sr(base[k]) for k in K])),
               col_per_km=(cpk_a, cpk_b), stall=(int(sum(I.stall(arm[k]) for k in K)), int(sum(I.stall(base[k]) for k in K))),
               bootstrap_ci95_ds=I.boot(dd), rule=rule, verdict=verdict,
               per_route={k: [I.ds(arm[k]), I.ds(base[k]), arm[k]["status"], base[k]["status"]] for k in K})
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k != "per_route"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
