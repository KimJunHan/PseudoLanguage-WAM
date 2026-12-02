# 수정(2026-12-01): 새 파일 — 중간 판정(사전 등록 docs/b2d_agent_fix_20261130.md §7.3)의 K·문턱 근거. CPU, 기존 기록만 읽음(새 실행 결과 안 읽음).
#   잡음 자료: (R) 같은 모델·같은 교사 폴드 반복 = GRPO full_s0 Dev10(폴드 A·B) 와 220(같은 폴드)에 함께 있는 10 경로 × 2 폴드 = 20 짝.
#             (F) 220 폴드 A 대 폴드 B(같은 학생, 교사 폴드만 다름) 220 짝 — 반복 잡음의 상한 쪽 대리값.
#   중간 판정 규칙(§7.3): 계속 = ΔDS > 0 그리고 ΔSR ≥ 0(K 짝 평균, 새 − 기존). 아니면 중단.
#   모의: 짝 차이 = 잡음 표본(무작위 부호, 복원 추출) + 참 효과 δ. 경로별 DS 는 [0,100] 이 아니므로 잘라내지 않은 근사.
import glob, json, sys
import numpy as np

E = "/home1/irteam/data-vol1/src/HiP-AD_refactor/evaluation"
OUT = "/home1/irteam/data-vol1/src/HiP-AD_refactor/results/b2d_agent_fix_20261130/interim_noise.json"


def load(p):
    by = {}
    for f in glob.glob(p):
        for r in json.load(open(f))["_checkpoint"]["records"]:
            by[r["route_id"]] = r
    return by


def ds(r): return r["scores"]["score_composed"]
def sr(r):   # 공식 성공 정의(tools/eval_b2d_laq_closedloop.is_success 와 같음): Completed|Perfect 이고 min_speed 외 위반 없음
    if r["status"] not in ("Completed", "Perfect"):
        return 0.0
    return float(all((len(v) if isinstance(v, list) else v) == 0 for k, v in r["infractions"].items() if k != "min_speed_infractions"))
def stall(r): return float(r["status"] in ("Failed - TickRuntime", "Failed - Agent got blocked"))


rep_ds, rep_sr, rep_st = [], [], []
for fd in "AB":
    d = load(f"{E}/b2d_grpo_full_s0_dev10_fold{fd}/dev10/ckpt/*/*.json")
    t = load(f"{E}/b2d_grpo_full_s0_b2d220_fold{fd}/b2d220/ckpt/n16/*.json")
    for k in sorted(set(d) & set(t)):
        rep_ds.append(ds(d[k]) - ds(t[k])); rep_sr.append(sr(d[k]) - sr(t[k])); rep_st.append(stall(d[k]) - stall(t[k]))
A = load(f"{E}/b2d_grpo_full_s0_b2d220_foldA/b2d220/ckpt/n16/*.json")
B = load(f"{E}/b2d_grpo_full_s0_b2d220_foldB/b2d220/ckpt/n16/*.json")
ks = sorted(set(A) & set(B))
f_ds = [ds(A[k]) - ds(B[k]) for k in ks]; f_sr = [sr(A[k]) - sr(B[k]) for k in ks]; f_st = [stall(A[k]) - stall(B[k]) for k in ks]
rep_ds, rep_sr, rep_st, f_ds, f_sr, f_st = map(np.array, (rep_ds, rep_sr, rep_st, f_ds, f_sr, f_st))
res = dict(
    repeat=dict(n=len(rep_ds), sd_ds=float(rep_ds.std(ddof=1)), mean_abs_ds=float(np.abs(rep_ds).mean()),
                frac_ds_changed=float((np.abs(rep_ds) > 1e-6).mean()), sd_sr=float(rep_sr.std(ddof=1))),
    foldAB=dict(n=len(f_ds), sd_ds=float(f_ds.std(ddof=1)), mean_abs_ds=float(np.abs(f_ds).mean()),
                frac_ds_changed=float((np.abs(f_ds) > 1e-6).mean()), sd_sr=float(f_sr.std(ddof=1)), mean_ds=float(f_ds.mean())),
)
rng = np.random.default_rng(20261201)


def p_stop(noise_ds, noise_sr, K, dds, dsr, n=20000):
    # 잡음 짝 (ds, sr) 를 같이 뽑아(경로 단위 상관 유지) 부호를 무작위로 뒤집고 효과를 더한다
    idx = rng.integers(0, len(noise_ds), size=(n, K)); sg = rng.choice([-1.0, 1.0], size=(n, K))
    d = (noise_ds[idx] * sg).mean(1) + dds
    s = (noise_sr[idx] * sg).mean(1) + dsr
    return float(np.mean(~((d > 0) & (s >= 0))))


tab = {}
for name, nd, ns in (("repeat", rep_ds, rep_sr), ("foldAB", f_ds, f_sr)):
    for K in (8, 16, 32, 48, 64, 96):
        for dds, dsr in ((0, 0), (3, 0.03), (5, 0.05), (8, 0.08), (-3, -0.03)):
            tab[f"{name}|K{K}|dDS{dds}|dSR{dsr}"] = p_stop(nd, ns, K, dds, dsr)
res["p_stop"] = tab


def p_drop_sel(nd, nst, K, dds, dst, n=20000):
    # 선택 중간 판정: 탈락 = ΔDS ≤ 0 그리고 Δ정지 ≥ 0 (K 짝 합, 갈래 − base r1). dst = 경로당 정지 확률 변화(음수 = 줄어듦)
    idx = rng.integers(0, len(nd), size=(n, K)); sg = rng.choice([-1.0, 1.0], size=(n, K))
    d = (nd[idx] * sg).mean(1) + dds
    st = (nst[idx] * sg).sum(1) + dst * K
    return float(np.mean((d <= 0) & (st >= 0)))


tab2 = {}
for name, nd, nst in (("repeat", rep_ds, rep_st), ("foldAB", f_ds, f_st)):
    for K in (18,):
        for dds, dst in ((0, 0), (3, -0.03), (5, -0.05), (8, -0.08), (-3, 0.03)):
            tab2[f"{name}|K{K}|dDS{dds}|dStall{dst}"] = p_drop_sel(nd, nst, K, dds, dst)
res["p_drop_selection"] = tab2

print(json.dumps({k: v for k, v in res.items() if not k.startswith("p_")}, ensure_ascii=False, indent=1))
for name in ("repeat", "foldAB"):
    print(name)
    for K in (8, 16, 32, 48, 64, 96):
        print(f"  K={K:3d} " + "  ".join(f"δ({dds:+d},{dsr:+.2f}):{tab[f'{name}|K{K}|dDS{dds}|dSR{dsr}']:.2f}"
                                       for dds, dsr in ((0, 0), (3, 0.03), (5, 0.05), (8, 0.08), (-3, -0.03))))
json.dump(res, open(OUT, "w"), indent=1, ensure_ascii=False)
for k, v in tab2.items():
    print("sel", k, f"{v:.2f}")
print("->", OUT)
