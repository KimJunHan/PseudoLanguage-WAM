# 수정(2026-12-01): 새 파일 — HiP-AD 공식 체크포인트 진단 판정(사전 등록 docs/b2d_hipad_control_20261130.md §8, 결과 보기 전 고정). CPU, 기록만 읽음.
#   official_diag_check_20261201.py --variant v2_off0   (두 반복 r1·r2 가 diag48 48 경로를 모두 최종 기록하면 판정, 한 번만 씀)
#   비교: 경로별 d_r = mean(공식 r1, r2) − mean(우리 GRPO full_s0 220 폴드 A, B) (같은 48 경로 → 96 짝 대 96 짝).
#   고정 상수(§8.3): σ_1회 = 22.99/√2 (같은 모델 반복 20 짝의 경로별 ΔDS 표준편차, interim_noise.json) → SE_DS = σ/√48 = 2.35, SE_SR = 0.51/√2/√48 = 0.052.
#     논문 수준(48 경로 환산) P_DS = 86.77 + (우리 48 평균 79.78 − 우리 220 평균 78.31) = 88.24, P_SR = 0.6909 + (0.5104 − 0.5136) = 0.688 → 간격 G_DS = 8.46.
#   판정: 모델 = D_DS ≥ +4.70(2 SE) 그리고 D_SR ≥ 0 / 하네스·환경 = D_DS ≤ +2.35(1 SE) 그리고 D_SR ≤ +0.10 / 그 밖 = 미결.
#        하네스·환경 중 D_DS ≤ −4.70 이면 '공식이 우리보다 낮음(하네스·환경 또는 공식 적재·fp16 문제)' 표시.
#   종료 코드 0 판정 / 10 기록 부족 / 2 오류.
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interim_check_20261201 as I

R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
E = os.environ.get("AGENTFIX_EVAL_ROOT", f"{R}/evaluation")
OUTD = os.environ.get("DIAG_OUT_DIR", f"{R}/results/b2d_hipad_control_20261130/diag48_20261201")
TAG = "custom_diag48_20261201"
SE_DS, SE_SR = 22.99 / np.sqrt(2) / np.sqrt(48), 0.51 / np.sqrt(2) / np.sqrt(48)
P_DS, P_SR = 88.24, 0.688


def coll(r):
    inf = r.get("infractions", {})
    return sum(len(inf.get(k, [])) for k in ("collisions_vehicle", "collisions_layout", "collisions_pedestrian"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", default="v2_off0", choices=["v2_off0", "v1_off0384"]); a = ap.parse_args()
    out = f"{OUTD}/verdict_{a.variant}.json"
    if os.path.exists(out):
        print(open(out).read()); return 0
    ids = json.load(open(f"{R}/results/b2d_agent_fix_20261130/interim_orders_20261201.json"))["b2d220"]["interim_route_ids"]
    off = [I.load(f"{E}/b2d_hipad_official_diag48_{a.variant}_r{k}/{TAG}/ckpt/n8/*.json") for k in (1, 2)]
    our = [I.load(f"{E}/b2d_grpo_full_s0_b2d220_fold{fd}/b2d220/ckpt/n16/*.json") for fd in "AB"]
    for k, o in enumerate(off, 1):
        miss = [i for i in ids if not I.final(o.get(i))]
        if miss:
            print(f"공식 r{k}: {48 - len(miss)}/48 기록 — 판정 안 함"); return 10
    if any(not I.final(u.get(i)) for u in our for i in ids):
        print("[오류] 우리 220 기록에 판정 불가 경로"); return 2
    f = lambda recs, fn, i: float(np.mean([fn(r[i]) for r in recs]))
    d_ds = [f(off, I.ds, i) - f(our, I.ds, i) for i in ids]; d_sr = [f(off, I.sr, i) - f(our, I.sr, i) for i in ids]
    D, Ds = float(np.mean(d_ds)), float(np.mean(d_sr))
    if D >= 2 * SE_DS and Ds >= 0:
        v = "model"
    elif D <= SE_DS and Ds <= 2 * SE_SR:
        v = "harness_env" + ("_official_lower" if D <= -2 * SE_DS else "")
    else:
        v = "undecided"
    res = dict(variant=a.variant, verdict=v, D_DS=D, D_SR=Ds, SE_DS=SE_DS, SE_SR=SE_SR, paper_level_DS48=P_DS, paper_level_SR48=P_SR,
               official_DS=float(np.mean([f(off, I.ds, i) for i in ids])),
               official_SR=float(np.mean([f(off, I.sr, i) for i in ids])),
               ours_DS=float(np.mean([f(our, I.ds, i) for i in ids])), ours_SR=float(np.mean([f(our, I.sr, i) for i in ids])),
               official_per_rep_DS=[float(np.mean([I.ds(o[i]) for i in ids])) for o in off],
               official_stall=[sum(I.stall(o[i]) for i in ids) for o in off], ours_stall=[sum(I.stall(u[i]) for i in ids) for u in our],
               official_collisions=[sum(coll(o[i]) for i in ids) for o in off], ours_collisions=[sum(coll(u[i]) for i in ids) for u in our],
               bootstrap_ci95_D_DS=I.boot(d_ds), rule="model iff D_DS>=2SE and D_SR>=0; harness_env iff D_DS<=1SE and D_SR<=2SE_SR; else undecided",
               per_route={i: [[I.ds(o[i]) for o in off], [I.ds(u[i]) for u in our], [o[i]["status"] for o in off]] for i in ids})
    os.makedirs(OUTD, exist_ok=True); tmp = out + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1, ensure_ascii=False); os.replace(tmp, out)
    print(json.dumps({k: x for k, x in res.items() if k != "per_route"}, ensure_ascii=False, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
