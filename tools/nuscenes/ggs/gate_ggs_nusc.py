# 신규(2026-12-01): GGS-N 관문 판정(CPU) — 사전 등록 docs/ggs_planner_design_20261201.md §4.2(12-01 17 시대 고정, 무수정)를 그대로 코드로.
#   입력: <root>/dump/{none,G,Gshuf,Goff}_s{0,1,2}/dump.pt (tools/nuscenes/ggs/dump_eval_nusc.py — 겹 B 장면 stride 4, val 안 씀).
#   표본 = 미래 GT 완전(fut 있음·gt_mask 모두 1) — 평가기(tools/eval_nusc_planning.py)와 같은 규칙. 군·시드 사이 표본 token 집합이 같아야 한다.
#   지표(표본별, 평가기와 같은 STP3 누적 평균 정의 (c1 + c2 + c3)/3, c_k = 0.5..k s 평균):
#     L2 = 선택 모드(모델 출력 plan_temp_2hz)와 GT 의 거리, col = single_coll(선택 모드) ∧ ¬single_coll(GT)(GT 자차 충돌 시점 제외),
#     minL2 = 정답 명령 그룹 16 모드 중 표본별 L2 최소(보고용).
#   통과(§4.2) = 모두:
#     (1) 평균 ΔL2(G − none) ≤ −0.010 m 그리고 세 시드 모두 < 0
#     (2) 평균 Δ충돌(G − none) ≤ +0.02 %p
#     (3) 평균 ΔL2(G − Gshuf) ≤ −0.010 m 그리고 세 시드 < 0
#     (4) 평균 ΔL2(G − Goff) ≤ −0.010 m 그리고 세 시드 < 0
#     (5) 세 대비(none·Gshuf·Goff) 각각 3 시드 평균 ΔL2 의 장면 부트스트랩(10,000, 시드 0) — §4.2 의 '0.83 백분위 < 0' 은 §4.1 의
#         'Bonferroni 3·양측 5 % → 한쪽 0.83 %' 를 L2(작을수록 좋음)로 뒤집은 것으로 읽어 **상위 0.83 % 점(99.17 백분위) < 0** 으로 구현
#         (해석 — 문서 §4 에 '사용자 확인 필요' 로 적음).
#   1 만 통과하고 3·4 를 못 넘으면 "Gaussian 렌더 조건은 도움이 되나 교사 기여 아님" — 기여로 쓰지 않는다(절대 규칙).
#   사용: PYTHONPATH=. python tools/nuscenes/ggs/gate_ggs_nusc.py --root results/ggs_nusc_20261201 --out results/ggs_nusc_20261201/decision.json
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
ARMS = ("none", "G", "Gshuf", "Goff")
SEEDS = (0, 1, 2)
T = 6


def stp3(v):
    """(N, 6) 시각별 → (N,) (c1 + c2 + c3)/3, c_k = 앞 2k 개 평균."""
    c = np.cumsum(v, 1) / np.arange(1, v.shape[1] + 1)
    return (c[:, 1] + c[:, 3] + c[:, 5]) / 3.0


def sample_metrics(samples):
    """표본 목록 → dict(token → (L2, col, minL2, scene))."""
    import torch
    from tools.eval_nusc_planning import single_coll
    out = {}
    for s in samples:
        if s["fut"] is None or not bool(np.all(s["gt_mask"])):
            continue
        gt = torch.as_tensor(s["gt"])
        plan = torch.as_tensor(np.asarray(s["plan"], np.float32)[:T, :2])
        gc = single_coll(gt, s["fut"])
        col = (single_coll(plan.clone(), s["fut"]) & ~gc).float().numpy()[None]
        l2 = torch.sqrt(((plan - gt) ** 2).sum(-1)).numpy()[None]
        modes = torch.as_tensor(s["reg"][:, :T])
        ml2 = stp3(torch.sqrt(((modes - gt[None]) ** 2).sum(-1)).numpy())
        out[s["token"]] = (float(stp3(l2)[0]), float(stp3(col)[0]), float(ml2.min()), s["scene"])
    return out


def load(root, arm, s):
    import torch
    d = torch.load(os.path.join(root, "dump", f"{arm}_s{s}", "dump.pt"), map_location="cpu", weights_only=False)
    if d["smoke"]:
        raise SystemExit(f"{arm}_s{s}: 스모크 기록으로는 판정하지 않는다")
    if not str(d["ann_file"]).endswith("ggsB_train.pkl"):
        raise SystemExit(f"{arm}_s{s}: 겹 B 기록이 아니다")
    return sample_metrics(d["samples"])


def decide(M, n_boot=10000, boot_seed=0):
    """M[(arm, s)] = dict(token → (L2, col, minL2, scene)). 판정 dict."""
    toks = sorted(M[("none", 0)])
    for k, v in M.items():
        if sorted(v) != toks:
            raise SystemExit(f"{k}: 표본 token 집합이 none_s0 와 다르다")
    scene = np.array([M[("none", 0)][t][3] for t in toks])
    us, inv = np.unique(scene, return_inverse=True)
    A = {k: np.array([[v[t][j] for t in toks] for j in range(3)]) for k, v in M.items()}   # (3, N): L2, col, minL2
    summ = {}
    for arm in ARMS:
        summ[arm] = {f"s{s}": dict(L2=float(A[(arm, s)][0].mean()), col_pct=100 * float(A[(arm, s)][1].mean()),
                                   minL2=float(A[(arm, s)][2].mean())) for s in SEEDS}
        summ[arm]["mean"] = {k: float(np.mean([summ[arm][f"s{s}"][k] for s in SEEDS])) for k in ("L2", "col_pct", "minL2")}
    rng = np.random.default_rng(boot_seed)
    nS = len(us)
    boots = rng.integers(0, nS, size=(n_boot, nS))
    cnt = np.stack([np.bincount(b, minlength=nS) for b in boots])                          # (n_boot, nS) 장면 가중
    w = cnt[:, inv].astype(np.float64)                                                     # (n_boot, N)
    con = {}
    for ref in ("none", "Gshuf", "Goff"):
        d_seed = [A[("G", s)][0] - A[(ref, s)][0] for s in SEEDS]                          # 표본별 ΔL2
        dm = np.mean(d_seed, 0)
        bs = (w @ dm) / w.sum(1)
        con[ref] = dict(dL2_mean=float(dm.mean()), dL2_seeds=[float(x.mean()) for x in d_seed],
                        boot_p99_17=float(np.quantile(bs, 1 - 0.0083)), boot_p0_83=float(np.quantile(bs, 0.0083)))
    dcol = float(np.mean([A[("G", s)][1].mean() - A[("none", s)][1].mean() for s in SEEDS])) * 100
    crit = {
        "1_dL2_G_none<=-0.010_all_seeds<0": con["none"]["dL2_mean"] <= -0.010 and all(x < 0 for x in con["none"]["dL2_seeds"]),
        "2_dcol_G_none<=+0.02pp": dcol <= 0.02,
        "3_dL2_G_shuf<=-0.010_all_seeds<0": con["Gshuf"]["dL2_mean"] <= -0.010 and all(x < 0 for x in con["Gshuf"]["dL2_seeds"]),
        "4_dL2_G_off<=-0.010_all_seeds<0": con["Goff"]["dL2_mean"] <= -0.010 and all(x < 0 for x in con["Goff"]["dL2_seeds"]),
        "5_boot_p99.17<0_three": all(con[r]["boot_p99_17"] < 0 for r in con),
    }
    passed = all(crit.values())
    if passed:
        verdict = "PASS — 교사 Gaussian 렌더 조건이 L2 를 줄이고 교사 귀속(섞기·끔)도 통과"
    elif crit["1_dL2_G_none<=-0.010_all_seeds<0"] and not (crit["3_dL2_G_shuf<=-0.010_all_seeds<0"] and crit["4_dL2_G_off<=-0.010_all_seeds<0"]):
        verdict = "FAIL(기여 아님) — Gaussian 렌더 조건은 도움이 되나 교사 기여 아님(절대 규칙: 기여로 쓰지 않음)"
    else:
        verdict = "FAIL — 멈춤, 진단만"
    return dict(n_samples=len(toks), n_scenes=nS, summary=summ, contrasts=con, dcol_G_none_pp=dcol, criteria=crit, passed=passed,
                verdict=verdict, rule="docs/ggs_planner_design_20261201.md §4.2(부트스트랩 방향 해석은 문서 §4 참조)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/ggs_nusc_20261201")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    M = {(arm, s): load(a.root, arm, s) for arm in ARMS for s in SEEDS}
    res = decide(M)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    print("GGS_N_GATE", "PASS" if res["passed"] else "FAIL")


if __name__ == "__main__":
    main()
