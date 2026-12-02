# 신규(2026-12-02): splat 재채점 통일 — B2D 개방 루프 val 1 회 판정(사전 등록 docs/b2d_splat_select_prereg_20261202.md).
"""새 선택(SparsePlanDecoderSplatUnified) results.pkl vs 현 배포(GRPO full_s0 EMA, box·refer argmax) results.pkl.
- 요약 = tools/b2d/summarize_openloop_plan.py 의 summarize(같은 식: fut_valid 표본 평균, L2 avg = 1/2/3 s 평균, col = obj_box_col 1/2/3 s 평균 %).
- 기준 재현 단언: 현 배포 요약이 기록 plan_b2d.json(0.98726 / 0.13470 %) 과 같아야 한다.
- clip(경로 폴더) 단위 부트스트랩 10,000 회(시드 0): ΔL2 avg, Δcol 의 95 % 구간.
- 진단: 모드가 바뀐 프레임 비율(plan_spat_2m 다름), 정지 게이트(plan_speed_5hz 전부 0) 비율 양쪽.
- 사전 등록 해시가 맞을 때만, judge.json 이 있으면 거부(1 회).
사용: PYTHONPATH=. python tools/splat_unify/b2d_openloop_judge.py --new <results.pkl> --out <judge.json>
"""
import argparse
import hashlib
import json
import os
import pickle  # 저장소 자체 산출(b2d_infos_val.pkl) — 외부 입력 아님
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.b2d.summarize_openloop_plan import KEYS, load, summarize  # noqa: E402

PREREG = os.path.join(ROOT, "docs", "b2d_splat_select_prereg_20261202.md")
PREREG_SHA = os.path.join(ROOT, "results", "splat_unify_20261202", "b2d_prereg.sha256")
BASE = os.path.join(ROOT, "evaluation", "b2d_grpo_20261112_full_s0_ema_det")
NI_L2, NI_COL = 0.010, 0.02


def per_sample(res):
    v = np.array([bool(r["metric_results"]["fut_valid_flag"]) for r in res])
    l2 = np.array([np.mean([r["metric_results"][f"plan_L2_{s}s"] for s in (1, 2, 3)]) for r in res])
    col = np.array([100 * np.mean([r["metric_results"][f"plan_obj_box_col_{s}s"] for s in (1, 2, 3)]) for r in res])
    return v, l2, col


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--new", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--infos", default=None)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} 있음 — val 판정은 1 회")
    want = open(PREREG_SHA).read().split()[0]
    got = hashlib.sha256(open(PREREG, "rb").read()).hexdigest()
    if want != got:
        raise SystemExit("사전 등록 해시 불일치")
    base_rec = json.load(open(os.path.join(BASE, "plan_b2d.json")))
    rb = load(os.path.join(BASE, "results.pkl")); sb = summarize(rb)
    for k in ("plan_L2_avg", "plan_obj_box_col_avg_pct", "n_valid", "n_total"):
        if abs(sb[k] - base_rec[k]) > 1e-12:
            raise SystemExit(f"기준 재현 실패 {k}: {sb[k]} vs {base_rec[k]}")
    rn = load(a.new); sn = summarize(rn)
    if len(rn) != len(rb):
        raise SystemExit("표본 수 다름")
    vb, lb, cb = per_sample(rb); vn, ln, cn = per_sample(rn)
    if not np.array_equal(vb, vn):
        raise SystemExit("fut_valid 표본이 다르다")
    infos_f = a.infos or os.path.join(ROOT, "data", "infos", "b2d_infos_val.pkl")
    infos = pickle.load(open(infos_f, "rb"))
    infos = infos["infos"] if isinstance(infos, dict) and "infos" in infos else infos
    if len(infos) != len(rb):
        raise SystemExit(f"infos {len(infos)} != results {len(rb)}")
    clip = np.array([os.path.basename(str(i["folder"]).rstrip("/")) for i in infos])
    # 진단
    sp_b = [np.asarray(r["img_bbox"]["plan_spat_2m"]) for r in rb]; sp_n = [np.asarray(r["img_bbox"]["plan_spat_2m"]) for r in rn]
    changed = np.array([not np.array_equal(x, y) for x, y in zip(sp_b, sp_n)])
    stop = lambda rr: np.array([not np.asarray(r["img_bbox"]["plan_speed_5hz"]).any() for r in rr])
    stop_b, stop_n = stop(rb), stop(rn)
    # clip 부트스트랩
    m = vb
    uc, inv = np.unique(clip[m], return_inverse=True)
    dl = (ln - lb)[m]; dc = (cn - cb)[m]
    S_l = np.bincount(inv, dl); S_c = np.bincount(inv, dc); N = np.bincount(inv)
    rng = np.random.default_rng(0); B = 10000
    bl = np.empty(B); bc = np.empty(B)
    for i in range(B):
        w = np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc))
        bl[i] = (w * S_l).sum() / (w * N).sum(); bc[i] = (w * S_c).sum() / (w * N).sum()
    dL2 = sn["plan_L2_avg"] - sb["plan_L2_avg"]; dC = sn["plan_obj_box_col_avg_pct"] - sb["plan_obj_box_col_avg_pct"]
    out = dict(prereg_sha256=got, base=sb, new=sn, dL2_avg=dL2, dcol_avg_pct=dC,
               dL2_ci95=[float(np.percentile(bl, 2.5)), float(np.percentile(bl, 97.5))],
               dcol_ci95=[float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
               n_clips=int(len(uc)), noninferior=bool(dL2 <= NI_L2 and dC <= NI_COL),
               improve_L2=bool(np.percentile(bl, 97.5) < 0), improve_col=bool(np.percentile(bc, 97.5) < 0),
               mode_changed_frac=float(changed.mean()), mode_changed_frac_valid=float(changed[m].mean()),
               stop_gate_frac_base=float(stop_b.mean()), stop_gate_frac_new=float(stop_n.mean()),
               per_horizon={k: [sb[k], sn[k]] for k in KEYS})
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
