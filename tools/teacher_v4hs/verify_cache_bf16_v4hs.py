# 수정(2026-12-04): 센서 감독 교사 v4HS 캐시 속도 수정 검증 — 새 파일(CPU). 같은 표본의 기준(fp32·표본 하나) 캐시와 후보(fp32·묶음) 캐시 비교(bf16 은 사용자 12-04 지시로 금지).
"""기준(사용자 12-04 "성능 절대 떨어지면안된다"): fp32 묶음 vs fp32 표본 하나, 표본마다 은닉 코사인 ≥ 0.99999 ∧ 해독 값 최대 절대차 ≤ 1e-3(넘으면 표본 하나 유지). 보고: 토큰별 코사인 최솟값,
해독 상자 일치(기준 점수 ≥ 0.3 질의의 |Δ점수|, |Δ중심| m; 전 질의 |Δ점수|), 통과 여부.
사용: python tools/teacher_v4hs/verify_cache_bf16_v4hs.py --ref <root_fp32> --cand <root_bf16> --out <json>"""
import argparse
import json
import os

import numpy as np
import torch


def cos(a, b):
    a = a.double().reshape(-1); b = b.double().reshape(-1)   # float64 누적(fp32 누적 오차로 1 을 넘는 값 방지)
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-12))


def tokcos_min(a, b):
    a = a.double(); b = b.double()
    c = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-12)
    return float(c.min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True); ap.add_argument("--cand", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, default=0.99999)  # fp32 묶음 vs 표본 하나: 재결합 잡음 수준만 허용
    ap.add_argument("--dec_tol", type=float, default=1e-3)  # 해독 값(점수·m·m/s) 최대 절대차 허용
    a = ap.parse_args()
    toks = sorted(f[:-3] for f in os.listdir(os.path.join(a.ref, "context")) if f.endswith(".pt"))
    toks = [t for t in toks if os.path.exists(os.path.join(a.cand, "context", t + ".pt"))]
    rows = []
    for t in toks:
        rc = torch.load(os.path.join(a.ref, "context", t + ".pt"), weights_only=True)
        cc = torch.load(os.path.join(a.cand, "context", t + ".pt"), weights_only=True)
        rr = torch.load(os.path.join(a.ref, "reghead", t + ".pt"), weights_only=True)
        cr = torch.load(os.path.join(a.cand, "reghead", t + ".pt"), weights_only=True)
        dr, dc = rr["decoded"].numpy(), cr["decoded"].numpy()
        m = dr[:, 0] >= 0.3
        rows.append(dict(token=t, cos_ctx=cos(rc["hidden"], cc["hidden"]), cos_reg=cos(rr["hidden"], cr["hidden"]),
                         maxabs_ctx=float((rc["hidden"].float() - cc["hidden"].float()).abs().max()),
                         maxabs_reg=float((rr["hidden"].float() - cr["hidden"].float()).abs().max()),
                         maxabs_decoded=float(np.abs(dr - dc).max()),
                         tokcos_ctx_min=tokcos_min(rc["hidden"], cc["hidden"]), tokcos_reg_min=tokcos_min(rr["hidden"], cr["hidden"]),
                         dscore_all_max=float(np.abs(dr[:, 0] - dc[:, 0]).max()),
                         dscore_ge03=np.abs(dr[m, 0] - dc[m, 0]).tolist(),
                         dcenter_ge03=np.hypot(dr[m, 2] - dc[m, 2], dr[m, 3] - dc[m, 3]).tolist(),
                         n_ge03_ref=int(m.sum()), n_ge03_cand=int((dc[:, 0] >= 0.3).sum())))
    ds = np.concatenate([r["dscore_ge03"] for r in rows]) if rows else np.zeros(0)
    dcn = np.concatenate([r["dcenter_ge03"] for r in rows]) if rows else np.zeros(0)
    q = lambda x: dict(mean=float(np.mean(x)), p50=float(np.median(x)), p95=float(np.percentile(x, 95)), max=float(np.max(x))) if len(x) else None  # noqa: E731
    cc_ = np.array([r["cos_ctx"] for r in rows]); cr_ = np.array([r["cos_reg"] for r in rows])
    res = dict(n=len(rows), thr=a.thr, pass_=bool(len(rows) >= 50 and (cc_ >= a.thr).all() and (cr_ >= a.thr).all() and max(r["maxabs_decoded"] for r in rows) <= a.dec_tol),
               cos_ctx=dict(min=float(cc_.min()), mean=float(cc_.mean())), cos_reg=dict(min=float(cr_.min()), mean=float(cr_.mean())),
               maxabs_ctx=float(max(r["maxabs_ctx"] for r in rows)), maxabs_reg=float(max(r["maxabs_reg"] for r in rows)),
               maxabs_decoded=float(max(r["maxabs_decoded"] for r in rows)),
               tokcos_ctx_min=float(min(r["tokcos_ctx_min"] for r in rows)), tokcos_reg_min=float(min(r["tokcos_reg_min"] for r in rows)),
               dscore_ge03=q(ds), dcenter_ge03_m=q(dcn), dscore_all_max=float(max(r["dscore_all_max"] for r in rows)),
               n_ge03_ref=int(sum(r["n_ge03_ref"] for r in rows)), n_ge03_cand=int(sum(r["n_ge03_cand"] for r in rows)),
               ref=a.ref, cand=a.cand, rows=rows)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)
    raise SystemExit(0 if res["pass_"] else 3)


if __name__ == "__main__":
    main()
