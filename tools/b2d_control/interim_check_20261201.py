# 수정(2026-12-01): 새 파일 — 중간 판정(사전 등록 docs/b2d_agent_fix_20261130.md §7.3). CPU, 기록만 읽음. 판정은 한 번만 쓴다(이미 있으면 다시 쓰지 않음).
#   selection --arm a|ac : 갈래 r1 이 우선 집합 P(18 조각, results/b2d_agent_fix_20261130/interim_orders_20261201.json)를 모두 기록하고
#                          sel_base_r1 이 완료(DONE)되면, P 위에서 짝 비교(갈래 r1 − base r1).
#                          탈락 = ΔDS(평균) ≤ 0 그리고 Δ정지(TickRuntime·Agent got blocked 수) ≥ 0. 아니면 계속.
#   b2d220 --kept a|ac   : 두 폴드 새 220 실행이 중간 집합(48 경로/폴드)을 모두 기록하면, 같은 폴드 종전 220(b2d_grpo_full_s0_b2d220_fold{A,B})과
#                          경로별 짝 비교, 두 폴드를 합친 96 짝. 계속 = ΔDS(평균) > 0 그리고 ΔSR(평균) ≥ 0. 아니면 중단.
#   기록 상태가 기반시설 실패(Simulation/Agent crashed, couldn't be set up, sensors invalid, 빈·Started)면 그 경로는 아직 판정 불가로 본다(기다림).
#   종료 코드: 0 = 판정함(json 의 verdict), 10 = 아직 판정 불가(기록 부족), 2 = 오류.
import argparse, glob, json, os, sys
import numpy as np

R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
E = os.environ.get("AGENTFIX_EVAL_ROOT", f"{R}/evaluation")       # 시험용으로만 바꿈
C = os.environ.get("AGENTFIX_CTRL_ROOT", f"{R}/results/b2d_agent_fix_20261130")
META = f"{R}/results/b2d_agent_fix_20261130/interim_orders_20261201.json"
STALL = ("Failed - TickRuntime", "Failed - Agent got blocked")
INFRA = ("Simulation crashed", "Agent crashed", "couldn't be set up", "sensors were invalid")


def load(pat):
    by = {}
    for f in sorted(glob.glob(pat)):
        try:
            recs = json.load(open(f))["_checkpoint"]["records"]
        except Exception:
            continue   # 평가기가 쓰는 중인 파일 — 다음 확인 때 다시 읽는다
        for r in recs:
            by[r["route_id"]] = r
    return by


def final(r):
    return r is not None and r["status"] not in ("", "Started") and not any(m in r["status"] for m in INFRA)


def ds(r): return float(r["scores"]["score_composed"])
def stall(r): return int(r["status"] in STALL)
def sr(r):   # tools/eval_b2d_laq_closedloop.is_success 와 같은 정의
    if r["status"] not in ("Completed", "Perfect"):
        return 0.0
    return float(all((len(v) if isinstance(v, list) else v) == 0 for k, v in r["infractions"].items() if k != "min_speed_infractions"))


def boot(d, seed=20261201, n=10000):
    rng = np.random.default_rng(seed); d = np.asarray(d, float)
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selection", "b2d220"])
    ap.add_argument("--arm", choices=["a", "ac"])
    ap.add_argument("--kept", choices=["a", "ac"])
    ap.add_argument("--folds", default="AB", choices=["AB", "A"], help="220: GPU 하나로 폴드를 차례로 돌 때만 A(폴드 A 48 짝)")
    a = ap.parse_args()
    meta = json.load(open(META))
    if a.mode == "selection":
        out = f"{C}/interim_selection_{a.arm}.json"
        if os.path.exists(out):
            print(f"이미 판정됨: {out}"); print(open(out).read()); return 0
        P = meta["selection"]["priority_route_ids"]
        if not os.path.exists(f"{E}/b2d_agentfix_sel_base_r1/custom_cuts_all/DONE"):
            print("sel_base_r1 미완료 — 판정 안 함"); return 10
        base = load(f"{E}/b2d_agentfix_sel_base_r1/custom_cuts_all/ckpt/n8/*.json")
        arm = load(f"{E}/b2d_agentfix_sel_{a.arm}_r1/custom_cuts_all/ckpt/n8/*.json")
        miss = [k for k in P if not final(arm.get(k)) or not final(base.get(k))]
        if miss:
            print(f"{a.arm} r1: 우선 집합 {len(P) - len(miss)}/{len(P)} 기록 — 판정 안 함"); return 10
        dd = [ds(arm[k]) - ds(base[k]) for k in P]
        dst = int(sum(stall(arm[k]) for k in P) - sum(stall(base[k]) for k in P))
        verdict = "drop" if (np.mean(dd) <= 0 and dst >= 0) else "continue"
        res = dict(mode="selection", arm=a.arm, K=len(P), delta_ds=float(np.mean(dd)), delta_stall=dst,
                   ds_arm=float(np.mean([ds(arm[k]) for k in P])), ds_base_r1=float(np.mean([ds(base[k]) for k in P])),
                   stall_arm=int(sum(stall(arm[k]) for k in P)), stall_base_r1=int(sum(stall(base[k]) for k in P)),
                   bootstrap_ci95_ds=boot(dd), rule="drop iff mean ΔDS <= 0 and Δstall >= 0 (arm r1 − base r1 on P)",
                   verdict=verdict, per_route={k: [ds(arm[k]), ds(base[k]), arm[k]["status"], base[k]["status"]] for k in P})
    else:
        out = f"{C}/interim_b2d220_{a.kept}.json"
        if os.path.exists(out):
            print(f"이미 판정됨: {out}"); print(open(out).read()); return 0
        ids = meta["b2d220"]["interim_route_ids"]
        tag = "custom_" + os.path.basename(meta["b2d220"]["xml"])[:-4]
        dd, dsr, per = [], [], {}
        for fd in a.folds:
            new = load(f"{E}/b2d_agentfix_{a.kept}_b2d220_fold{fd}/{tag}/ckpt/n16/*.json")
            old = load(f"{E}/b2d_grpo_full_s0_b2d220_fold{fd}/b2d220/ckpt/n16/*.json")
            miss = [k for k in ids if not final(new.get(k))]
            if miss:
                print(f"폴드 {fd}: 중간 집합 {len(ids) - len(miss)}/{len(ids)} 기록 — 판정 안 함"); return 10
            bad = [k for k in ids if not final(old.get(k))]
            if bad:
                print(f"[오류] 종전 폴드 {fd} 기록에 판정 불가 경로 {bad}"); return 2
            d1 = [ds(new[k]) - ds(old[k]) for k in ids]; s1 = [sr(new[k]) - sr(old[k]) for k in ids]
            per[fd] = dict(delta_ds=float(np.mean(d1)), delta_sr=float(np.mean(s1)), ds_new=float(np.mean([ds(new[k]) for k in ids])),
                           ds_old=float(np.mean([ds(old[k]) for k in ids])), sr_new=float(np.mean([sr(new[k]) for k in ids])),
                           sr_old=float(np.mean([sr(old[k]) for k in ids])), bootstrap_ci95_ds=boot(d1))
            dd += d1; dsr += s1
        verdict = "continue" if (np.mean(dd) > 0 and np.mean(dsr) >= 0) else "stop"
        res = dict(mode="b2d220", kept=a.kept, folds=a.folds, K_per_fold=len(ids), pairs=len(dd), delta_ds=float(np.mean(dd)), delta_sr=float(np.mean(dsr)),
                   bootstrap_ci95_ds=boot(dd), per_fold=per, rule="continue iff pooled mean ΔDS > 0 and ΔSR >= 0 (new − old 220, same fold, same routes)",
                   verdict=verdict)
    tmp = out + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, out)
    print(json.dumps({k: v for k, v in res.items() if k != "per_route"}, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
