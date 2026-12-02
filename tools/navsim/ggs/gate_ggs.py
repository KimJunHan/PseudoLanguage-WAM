# 신규(2026-12-01): GGS-G1 판정 — docs/ggs_planner_design_20261201.md §4.1 사전 등록(12-01 17 시대, 결과 보기 전)을 그대로 옮긴다. 규칙을 바꾸지 않는다.
#   입력: 군 G·Gshuf·Goff × 시드 0·1·2 의 덤프(--root/dump/<군>_s<s>/modes.npz)·채점(score/scores.npz), 기준 none = G1 mf 군 재사용
#         (--none-root/dump/mf_s<s>, 기본 results/meanflow_20261130). 평가 token = navtrain 옛 tune 사슬 창 9,002 개(모든 군 같은 token·같은 순서 단언).
#   지표(token 평균, ×100): oracle_nv(주) · top1 · top1 하위 점수(NC = no_at_fault_collisions, DAC = drivable_area_compliance). 정의는 G1 gate_mf.py 와 같다.
#   통과 = 아래 모두:
#     1 효과:   3 시드 평균 Δoracle_nv(G − none) ≥ +0.30, 세 시드 모두 > 0, 3 시드 평균 Δtop1(G − none) ≥ −0.10
#     2 교사:   평균 Δoracle_nv(G − Gshuf) ≥ +0.15·세 시드 > 0, 평균 Δoracle_nv(G − Goff) ≥ +0.15·세 시드 > 0
#     3 다중:   세 대비(none·Gshuf·Goff) 각각 3 시드 평균 token Δoracle_nv 의 로그 단위 부트스트랩(10,000 회, 시드 0) 0.83 백분위 > 0
#     4 안전:   3 시드 평균 Δ(top1 NC 하위 점수 ×100)(G − none) ≥ −0.20
#   1 만 통과하고 2 를 못 넘으면 "Gaussian 렌더 조건은 도움이 되나 교사 기여 아님"(기여로 쓰지 않음). 보조(판정 밖): 후보 최소 ADE(--gt-pkl 줄 때).
#   사용: $NAVSIM_PY tools/navsim/ggs/gate_ggs.py --root results/ggs_20261201 --out results/ggs_20261201/decision.json [--gt-pkl <navtrain pkl>]
import argparse
import json
import os
import os.path as osp

import numpy as np

SEEDS = (0, 1, 2)
ARMS = ("G", "Gshuf", "Goff")
N_BOOT, PCT, BOOT_SEED = 10000, 0.83, 0
NC, DAC = "no_at_fault_collisions", "drivable_area_compliance"


def load(d):
    m = np.load(osp.join(d, "modes.npz"), allow_pickle=False)
    s = np.load(osp.join(d, "score", "scores.npz"), allow_pickle=False)
    if not (np.array_equal(m["tokens"], s["tokens"]) and np.array_equal(m["sel"], s["sel"])):
        raise RuntimeError(f"{d}: 덤프·채점 token/sel 불일치")
    ep = s["epdms"].astype(np.float64)
    if not np.isfinite(ep).all():
        raise RuntimeError(f"{d}: 비유한 EPDMS")
    return dict(tokens=m["tokens"], frame_tokens=m["frame_tokens"] if "frame_tokens" in m.files else None, sel=m["sel"],
                veto=m["veto16"], modes=m["modes16"].astype(np.float64), ep=ep, sub=s["subscores"].astype(np.float64),
                names=[str(x) for x in s["subscore_names"]], log=s["log_name"])


def per_token(z):
    n = len(z["sel"])
    ar = np.arange(n)
    top1 = z["ep"][ar, z["sel"]]
    nv = np.where(z["veto"], -np.inf, z["ep"]).max(1)
    nv = np.where(np.isfinite(nv), nv, top1)
    sub = z["sub"][ar, z["sel"]]
    return dict(top1=top1 * 100, oracle_nv=nv * 100, nc=sub[:, z["names"].index(NC)] * 100, dac=sub[:, z["names"].index(DAC)] * 100)


def boot_pct(delta, logs, n=N_BOOT, pct=PCT, seed=BOOT_SEED):
    """로그 단위 부트스트랩: 로그를 복원 추출, 통계 = 뽑힌 로그 token 의 평균 delta(비율 추정 — G1 gate_mf 와 같은 식). pct 백분위."""
    u, inv = np.unique(logs, return_inverse=True)
    s, c = np.bincount(inv, weights=delta), np.bincount(inv)
    idx = np.random.default_rng(seed).integers(0, len(u), size=(n, len(u)))
    return float(np.percentile(s[idx].sum(1) / c[idx].sum(1), pct))


def decide(P, logs):
    """P[(arm, s)] = per_token dict(×100). arm ∈ {none, G, Gshuf, Goff}. 반환 결과 dict(규칙 1–4 와 판정)."""
    def d(x, y, k):
        return np.array([P[(x, s)][k].mean() - P[(y, s)][k].mean() for s in SEEDS])

    def pooled(x, y, k="oracle_nv"):
        return sum(P[(x, s)][k] - P[(y, s)][k] for s in SEEDS) / len(SEEDS)
    R = {}
    dO, dT = d("G", "none", "oracle_nv"), d("G", "none", "top1")
    R["c1"] = dict(d_oracle_nv=dO.tolist(), mean_d_oracle_nv=float(dO.mean()), d_top1=dT.tolist(), mean_d_top1=float(dT.mean()),
                   pass_=bool(dO.mean() >= 0.30 and (dO > 0).all() and dT.mean() >= -0.10))
    c2 = {}
    for c in ("Gshuf", "Goff"):
        x = d("G", c, "oracle_nv")
        c2[c] = dict(d_oracle_nv=x.tolist(), mean=float(x.mean()), pass_=bool(x.mean() >= 0.15 and (x > 0).all()))
    R["c2"] = dict(arms=c2, pass_=all(v["pass_"] for v in c2.values()))
    c3 = {c: boot_pct(pooled("G", c), logs) for c in ("none", "Gshuf", "Goff")}
    R["c3"] = dict(boot_p083=c3, pass_=all(v > 0 for v in c3.values()))
    dN = d("G", "none", "nc")
    R["c4"] = dict(d_nc_top1=dN.tolist(), mean=float(dN.mean()), pass_=bool(dN.mean() >= -0.20))
    R["diag"] = dict(d_dac_top1_G_none=d("G", "none", "dac").tolist(),
                     off_vs_none=dict(d_oracle_nv=d("Goff", "none", "oracle_nv").tolist(), d_top1=d("Goff", "none", "top1").tolist()),
                     shuf_vs_none=dict(d_oracle_nv=d("Gshuf", "none", "oracle_nv").tolist(), d_top1=d("Gshuf", "none", "top1").tolist()))
    ok = R["c1"]["pass_"] and R["c2"]["pass_"] and R["c3"]["pass_"] and R["c4"]["pass_"]
    R["pass_GGS_G1"] = bool(ok)
    if ok:
        R["decision"] = "PASS → 배포 판단은 G1b 와 합친 G2(전체 선택 파이프라인, held → navtest 1 회)로 따로 사용자 승인"
    elif R["c1"]["pass_"] and not R["c2"]["pass_"]:
        R["decision"] = "FAIL(1 통과·2 불통과): Gaussian 렌더 조건은 도움이 되나 교사 기여 아님 — 기여로 쓰지 않음, 멈춤·진단만"
    else:
        R["decision"] = "FAIL → 멈춤, 진단만"
    return R


def min_ade(z, gt_cum):
    """후보 16 개 중 정답 누적 궤적(8 × 2)과의 평균 L2 최소값(m) — 보조 지표(L2 대응), 판정 밖."""
    e = np.linalg.norm(z["modes"][..., :2] - gt_cum[:, None], axis=-1).mean(-1)
    return e.min(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--none-root", default="results/meanflow_20261130")
    ap.add_argument("--none-arm", default="mf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--gt-pkl", default=None, help="보조 ADE 용 navtrain info pkl(판정 밖)")
    a = ap.parse_args()
    Z = {}
    for s in SEEDS:
        Z[("none", s)] = load(osp.join(a.none_root, "dump", f"{a.none_arm}_s{s}"))
        for arm in ARMS:
            Z[(arm, s)] = load(osp.join(a.root, "dump", f"{arm}_s{s}"))
    ref = Z[("none", 0)]
    if len(ref["tokens"]) != 9002:
        raise RuntimeError(f"평가 token {len(ref['tokens'])} ≠ 9,002")
    for k, z in Z.items():
        if not (np.array_equal(z["tokens"], ref["tokens"]) and np.array_equal(z["log"], ref["log"])):
            raise RuntimeError(f"{k}: token·로그가 none s0 과 다름")
    P = {k: per_token(z) for k, z in Z.items()}
    R = decide(P, ref["log"])
    R["summary"] = {f"{k[0]}_s{k[1]}": {m: float(v.mean()) for m, v in p.items()} for k, p in P.items()}
    R["rule"] = ("§4.1: 1 mean Δoracle_nv(G−none) ≥ +0.30 & 세 시드 > 0 & mean Δtop1 ≥ −0.10; 2 mean Δoracle_nv(G−Gshuf), (G−Goff) 각 ≥ +0.15 & 세 시드 > 0; "
                 "3 세 대비 3 시드 평균 token Δoracle_nv 로그 부트스트랩(10,000, 시드 0) 0.83 백분위 > 0; 4 mean Δ(top1 NC ×100)(G−none) ≥ −0.20")
    R["n_tokens"] = int(len(ref["tokens"]))
    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    json.dump(R, open(a.out, "w"), indent=1, ensure_ascii=False)
    for c in ("c1", "c2", "c3", "c4"):
        print(c, json.dumps(R[c], ensure_ascii=False))
    print("판정:", R["decision"], flush=True)
    if a.gt_pkl:   # 보조(판정 뒤, 판정 파일은 이미 씀)
        import pickle
        infos = pickle.load(open(a.gt_pkl, "rb"))["infos"]
        by = {i["token"]: i for i in infos}
        ft = ref["frame_tokens"]
        if ft is None:
            raise RuntimeError("modes.npz 에 frame_tokens 가 없다 — ADE 불가")
        gts, oks = [], []
        for t in ft:
            i = by[str(t)]
            gts.append(np.cumsum(np.asarray(i["gt_ego_fut_trajs"], np.float64), 0)); oks.append(bool(np.asarray(i["gt_ego_fut_masks"]).all()))
        gt, ok = np.stack(gts), np.array(oks)
        ade = {f"{k[0]}_s{k[1]}": float(min_ade(z, gt)[ok].mean()) for k, z in Z.items()}
        json.dump(dict(min_ade_m=ade, n_valid=int(ok.sum()), note="보조 지표(판정 밖). 정답 = info gt_ego_fut_trajs 누적, 마스크 전부 유효 token 만"),
                  open(a.out.replace(".json", "_ade.json"), "w"), indent=1, ensure_ascii=False)
        print("보조 ADE:", json.dumps(ade))


if __name__ == "__main__":
    main()
