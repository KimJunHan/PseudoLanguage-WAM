# 신규(2026-11-30): MeanFlow 관문 G1 판정(사전 등록 docs/meanflow_planner_20261130.md §4 — 이 파일의 규칙을 결과 보기 전에 고정).
#   입력: 군(ctrl·mf) × 시드(0·1·2)의 navtrain 옛 tune 사슬 창 9,002 token 덤프(modes.npz)와 채점(score/scores.npz, score_chain_states.py:
#         후보 16 개마다 EPDMS(EC 제외 /14 식)·하위 점수). 덤프·채점은 결정적이며 두 군이 같은 token 을 쓴다(단언).
#   지표(token 평균, ×100):
#     top1        = 모델 자신의 선택(sel = rescore 뒤 argmax)의 EPDMS
#     oracle_nv   = 비거부(veto16 = False) 후보 중 최대 EPDMS(모두 거부면 sel) — **주 지표**(파이프라인이 고를 수 있는 후보의 질)
#     oracle_all  = 16 후보 최대 EPDMS
#     div_end     = 16 후보 끝점(ego 좌표 4 s) 쌍별 평균 거리(m), lat_spread = 끝점 횡(y) 표준편차(m), 둘 다 진단
#     sub_top1    = top1 후보의 하위 점수 평균(진단)
#   판정(G1, 사전 등록): 3 시드 평균 Δoracle_nv(mf − ctrl) ≥ +0.30 그리고 세 시드 모두 Δoracle_nv > 0
#                        그리고 3 시드 평균 Δtop1 ≥ −0.10. 셋 다 맞으면 PASS(→ G2 전체 파이프라인은 사용자 승인 뒤), 아니면 FAIL(멈춤).
#   로그 단위 짝지은 부트스트랩 95 % 구간(2,000 회, 시드 0 고정)은 참고로만 적는다.
#   사용: $NAVSIM_PY tools/navsim/meanflow/gate_mf.py --root results/meanflow_20261130 [--cur s0=<dir>,...] --out <json>
import argparse
import json
import os
import os.path as osp

import numpy as np


def load(d):
    m = np.load(osp.join(d, "modes.npz"), allow_pickle=False)
    s = np.load(osp.join(d, "score", "scores.npz"), allow_pickle=False)
    if not (np.array_equal(m["tokens"], s["tokens"]) and np.array_equal(m["sel"], s["sel"])):
        raise RuntimeError(f"{d}: 덤프·채점 token/sel 불일치")
    ep = s["epdms"].astype(np.float64)
    if not np.isfinite(ep).all():
        raise RuntimeError(f"{d}: 비유한 EPDMS")
    return dict(tokens=m["tokens"], sel=m["sel"], veto=m["veto16"], poses=m["poses16"].astype(np.float64), ep=ep,
                sub=s["subscores"].astype(np.float64), names=list(s["subscore_names"]), log=s["log_name"])


def per_token(z):
    n = len(z["sel"])
    ar = np.arange(n)
    top1 = z["ep"][ar, z["sel"]]
    nv = np.where(z["veto"], -np.inf, z["ep"]).max(1)
    nv = np.where(np.isfinite(nv), nv, top1)
    oa = z["ep"].max(1)
    end = z["poses"][:, :, -1, :2]
    dd = np.linalg.norm(end[:, :, None] - end[:, None], axis=-1)
    div = dd.sum((1, 2)) / (16 * 15)
    lat = end[..., 1].std(1)
    return dict(top1=top1, oracle_nv=nv, oracle_all=oa, div_end=div, lat_spread=lat)


def boot(delta, logs, n=2000, seed=0):
    u, inv = np.unique(logs, return_inverse=True)
    s = np.bincount(inv, weights=delta); c = np.bincount(inv)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u), size=(n, len(u)))
    m = s[idx].sum(1) / c[idx].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarize(z):
    p = per_token(z)
    out = {k: float(v.mean() * (100 if k in ("top1", "oracle_nv", "oracle_all") else 1)) for k, v in p.items()}
    out["sub_top1"] = {nm: float(z["sub"][np.arange(len(z["sel"])), z["sel"], i].mean() * 100) for i, nm in enumerate(z["names"])}
    out["veto_rate"] = float(z["veto"].mean())
    out["n"] = int(len(z["sel"]))
    return out, p


def main():
    # 수정(2026-11-30, 추가 군 mf_gmn — 문서 §8, 결과 보기 전): 군 여럿(mf, gmn)을 각각 ctrl 과 비교. 다중 비교:
    #   군마다 G1(평균 Δoracle_nv ≥ +0.30, 세 시드 > 0, 평균 Δtop1 ≥ −0.10) 그리고 3 시드 평균 Δoracle_nv 의 로그 단위 부트스트랩
    #   하한(Bonferroni: 군 2 개 → 1.25 백분위) > 0. 둘 다 통과하면 평균 Δoracle_nv 가 큰 군 하나만 G2 후보(사후 군 고르기 없음).
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default="mf,gmn")
    ap.add_argument("--cur", default="", help="참고용 현재 최종 덤프 s0=<dir>,s1=<dir>,... (같은 token 이어야 함, 판정에 안 씀)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")]
    arms = [x for x in a.arms.split(",") if x]
    alpha_pct = 2.5 / len(arms)
    cur = dict(kv.split("=") for kv in a.cur.split(",") if kv)
    res = dict(rule=f"군마다 G1: mean Δoracle_nv ≥ +0.30 & 모든 시드 Δoracle_nv > 0 & mean Δtop1 ≥ −0.10 & 3 시드 평균 Δoracle_nv 로그 부트스트랩 "
                    f"{alpha_pct:.2f} 백분위 > 0 (군 {len(arms)} 개 Bonferroni). 둘 이상 통과 시 평균 Δoracle_nv 최대 군 하나.",
               arms={})
    ctrl = {s: load(osp.join(a.root, "dump", f"ctrl_s{s}")) for s in seeds}
    pc = {s: per_token(ctrl[s]) for s in seeds}
    for arm in arms:
        R = dict(seeds={})
        dO, dT, pooled = [], [], None
        for s in seeds:
            zc, zm = ctrl[s], load(osp.join(a.root, "dump", f"{arm}_s{s}"))
            if not np.array_equal(zc["tokens"], zm["tokens"]):
                raise RuntimeError(f"{arm} s{s}: ctrl 과 token 다름")
            sc, _ = summarize(zc)
            sm, pm = summarize(zm)
            r = dict(ctrl=sc, arm=sm, delta={k: sm[k] - sc[k] for k in ("top1", "oracle_nv", "oracle_all", "div_end", "lat_spread")})
            r["ci95_log_boot"] = {k: [100 * x for x in boot(pm[k] - pc[s][k], zc["log"])] for k in ("top1", "oracle_nv")}
            key = f"s{s}"
            if key in cur:
                zr = load(cur[key])
                if not np.array_equal(zr["tokens"], zc["tokens"]):
                    raise RuntimeError(f"{key}: 현재 최종 덤프 token 이 다름")
                r["cur_ref"], _ = summarize(zr)
            R["seeds"][key] = r
            d = pm["oracle_nv"] - pc[s]["oracle_nv"]
            pooled = d if pooled is None else pooled + d
            dO.append(r["delta"]["oracle_nv"]); dT.append(r["delta"]["top1"])
            print(f"[{arm} s{s}] ctrl top1 {sc['top1']:.3f} oracle_nv {sc['oracle_nv']:.3f} div {sc['div_end']:.2f} m | "
                  f"{arm} top1 {sm['top1']:.3f} oracle_nv {sm['oracle_nv']:.3f} div {sm['div_end']:.2f} m | "
                  f"Δtop1 {dT[-1]:+.3f} Δoracle_nv {dO[-1]:+.3f}", flush=True)
        pooled = pooled / len(seeds)
        u, inv = np.unique(ctrl[seeds[0]]["log"], return_inverse=True)
        sm_, c_ = np.bincount(inv, weights=pooled), np.bincount(inv)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(u), size=(2000, len(u)))
        bm = sm_[idx].sum(1) / c_[idx].sum(1) * 100
        lo = float(np.percentile(bm, alpha_pct))
        mO, mT = float(np.mean(dO)), float(np.mean(dT))
        ok = (mO >= 0.30) and all(x > 0 for x in dO) and (mT >= -0.10) and (lo > 0)
        R.update(mean_delta_oracle_nv=mO, mean_delta_top1=mT, pooled_boot_lower=lo, pass_G1=bool(ok))
        res["arms"][arm] = R
        print(f"[{arm}] 평균 Δoracle_nv {mO:+.3f}, 평균 Δtop1 {mT:+.3f}, 부트스트랩 하한({alpha_pct:.2f}%) {lo:+.3f} → {'PASS' if ok else 'FAIL'}")
    passed = [k for k, v in res["arms"].items() if v["pass_G1"]]
    best = max(passed, key=lambda k: res["arms"][k]["mean_delta_oracle_nv"]) if passed else None
    res.update(pass_G1=bool(passed), selected_arm=best,
               decision=(f"PASS({best}) → G2(전체 파이프라인: 안전 헤드 창 덤프·heads_x 재학습·규칙 A·EC·판정기 재적합, tune ext) 는 사용자 승인 뒤"
                         if best else "FAIL → 멈춤(held·navtest 미사용)"))
    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("판정:", res["decision"])


if __name__ == "__main__":
    main()
