# 수정(2026-12-02): 새 파일 — 단계 ① 재선별 판정(사전 등록 docs/teacher_staged_rollout_20261202.md §3.4, 중간 문턱 — 12-02 사용자
#   "관문 수치 기준을 너무 높게 잡지는 말자"). 원 선별 도구의 출력(평가 summary·덤프)을 읽기만 한다. CPU.
"""P3 / P3b (지표가 표본 단위로 나오지 않는 nuScenes 전역 지표 → 시드 기준):
  E(효과)  : [ΔNDS(T−O) 3 시드 평균 > 0 ∧ 3 시드 중 ≥ 2 > 0] ∨ [ΔAMOTA(T−O) 같은 조건]   (경로 = 성립한 지표)
  A(귀속)  : 같은 지표 Δ(T−S) 평균 > 0 ∧ ≥ 2/3 시드 > 0
  N(안전)  : ΔmAP(T−O) 평균 ≥ −0.003 ∧ ΔNDS·ΔmAP·ΔAMOTA(T−base) 평균 ≥ −0.003
  PASS = E ∧ A ∧ N
L1 (표본 단위 계획 L2 → 장면 붓스트랩 10,000 회, 시드 2026, 3 시드 평균 표본 차):
  E : ΔL2(T−O) 평균 < 0 ∧ 95 % 구간(2.5–97.5 백분위) 상한 < 0
  A : ΔL2(T−S) 평균 < 0 ∧ 95 % 구간 상한 < 0
  N : Δ충돌(T−O) 3 시드 평균 ≤ +0.02 %p (score_nusc per_run 값)
  PASS = E ∧ A ∧ N"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RD = os.path.join(ROOT, sys.argv[1] if len(sys.argv) > 1 else "results/teacher_staged_rollout_20261202")
SEEDS = (0, 1, 2)
MARGIN_DET = -0.003
MARGIN_COL_PP = 0.02


def summ(d, tag, arm):
    p = os.path.join(d, f"{tag}_{arm}", "eval_dir", "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def judge_p3(kind):
    d = os.path.join(RD, "screens", kind); base = os.path.join(RD, "screens", "p3")
    S = {s: {a: summ(base if a == "base" else d, f"Bs{s}", a) for a in ("base", "T", "S", "O")} for s in SEEDS}
    if not all(all(S[s].values()) for s in SEEDS):
        return None
    dd = lambda a, b, k: np.array([S[s][a][k] - S[s][b][k] for s in SEEDS])  # noqa: E731
    up = lambda x: bool(x.mean() > 0 and (x > 0).sum() >= 2)  # noqa: E731
    route = [k for k in ("NDS", "AMOTA") if up(dd("T", "O", k))]
    E = bool(route); A = any(up(dd("T", "S", k)) for k in route)
    N = bool(dd("T", "O", "det_mAP").mean() >= MARGIN_DET and all(dd("T", "base", k).mean() >= MARGIN_DET for k in ("NDS", "det_mAP", "AMOTA")))
    r = {f"d_{a}{b}_{k}": dd(a, b, k).tolist() for a, b in (("T", "O"), ("T", "S"), ("T", "base"), ("O", "base"))
         for k in ("NDS", "det_mAP", "AMOTA", "map_mAP")}
    r.update(route=route, E_effect=E, A_attrib=bool(A), N_safety=N, PASS=bool(E and A and N))
    return r


def judge_l1():
    import torch
    L = os.path.join(RD, "l1")
    sj = os.path.join(L, "screen.json")
    if not os.path.exists(sj):
        return None
    per = {}
    for s in SEEDS:
        for a in ("O", "T", "S"):
            d = torch.load(os.path.join(L, f"{a}_s{s}", "dump.pt"), map_location="cpu", weights_only=False)["samples"]
            ev = [x for x in d if x["fut"] is not None]
            PL = np.stack([x["plan"][:6, :2] for x in ev]); GT = np.stack([x["gt"] for x in ev])
            l2 = np.sqrt(((PL - GT) ** 2).sum(-1)); c = [l2[..., :j + 1].mean(-1) for j in range(6)]
            per[(a, s)] = dict(l2=(c[1] + c[3] + c[5]) / 3, tok=[x["token"] for x in ev], scene=np.array([x["scene"] for x in ev]))
    tok0 = per[("O", 0)]["tok"]
    assert all(per[k]["tok"] == tok0 for k in per), "군·시드 표본 순서 다름"
    sc = per[("O", 0)]["scene"]; us = np.unique(sc); gi = [np.where(sc == u)[0] for u in us]
    rng = np.random.RandomState(2026)
    out = {}
    for b in ("O", "S"):
        dlt = np.mean([per[("T", s)]["l2"] - per[(b, s)]["l2"] for s in SEEDS], 0)
        bs = [dlt[np.concatenate([gi[k] for k in rng.randint(0, len(us), len(us))])].mean() for _ in range(10000)]
        out[f"dL2_T{b}"] = dict(mean=float(dlt.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                per_seed=[float(per[("T", s)]["l2"].mean() - per[(b, s)]["l2"].mean()) for s in SEEDS])
    pr = json.load(open(sj))["per_run"]
    dcol = float(np.mean([pr[f"T_s{s}"]["col_pct"] - pr[f"O_s{s}"]["col_pct"] for s in SEEDS]))
    E = out["dL2_TO"]["mean"] < 0 and out["dL2_TO"]["ci95"][1] < 0
    A = out["dL2_TS"]["mean"] < 0 and out["dL2_TS"]["ci95"][1] < 0
    N = dcol <= MARGIN_COL_PP
    out.update(dcol_TO_pp=dcol, n_eval=len(tok0), n_scenes=len(us), E_effect=bool(E), A_attrib=bool(A), N_safety=bool(N), PASS=bool(E and A and N))
    return out


def main():
    res = dict(time=time.strftime("%F %T"), rule="docs/teacher_staged_rollout_20261202.md §3.4(중간 문턱)",
               P3=judge_p3("p3"), P3b=judge_p3("p3b"), L1=judge_l1())
    json.dump(res, open(os.path.join(RD, "stage1_judge.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: (v["PASS"] if isinstance(v, dict) else v) for k, v in res.items() if k in ("P3", "P3b", "L1")}))


if __name__ == "__main__":
    main()
