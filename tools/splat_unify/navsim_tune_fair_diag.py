# 신규(2026-12-02): splat 통일 — NAVSIM tune(navtrain) 진단: 같은 덤프 입력(상위 64 에이전트)으로 box·splat 을 둘 다 다시 계산해 공정 비교.
#   선택·조정 없음(λ 1.0 공유 값 고정). 판정에 쓰지 않는다. navtest/navhard 는 읽지 않는다.
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/splat_unify/navsim_tune_fair_diag.py --seed s
import argparse, json, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools", "navsim_teacher_rerank")); sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "epdms90"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
    import torch
    torch.set_num_threads(8)
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    from tools.select_splat_rescore import _setup
    cfg = _setup(os.path.join(ROOT, "configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py"))
    import prep as NP
    d, A = NP.load_split(a.seed, "tune")
    pd = build_from_cfg(dict(cfg.model.head.onedecoder_head.plan_decoder), BBOX_CODERS)
    n = len(d["tokens"]); PS = np.zeros((n, 16), np.float32); BC = np.zeros((n, 16), bool)
    for s in range(0, n, 256):
        sl = slice(s, min(n, s + 256)); PS[sl], BC[sl] = NP.splat_box(pd, A, sl)
    z = np.load(f"results/navsim_teacher_rerank_20261202/prep_s{a.seed}_tune.npz")
    assert np.array_equal(z["PS"], PS)
    raw = z["raw"].astype(np.float64); e = z["epdms"]; ncf = z["ncf"]; ar = np.arange(n)
    bc = BC.copy(); bc[bc.all(1)] = False
    ls = -np.logaddexp(0, -raw)
    sel = dict(box_model=z["sel_dep"], box_dumpinput=(raw - 999 * bc).argmax(1),
               splat_dumpinput=(ls + np.log(np.clip(1 - PS.astype(np.float64), 1e-6, None))).argmax(1), raw=raw.argmax(1))
    r = {k: dict(epdms_noEC=float(e[ar, v].mean() * 100), nc_fail_pct=float(ncf[ar, v].mean() * 100)) for k, v in sel.items()}
    r["n"] = n
    os.makedirs("results/splat_unify_20261202", exist_ok=True)
    json.dump(r, open(f"results/splat_unify_20261202/navsim_tune_fair_diag_s{a.seed}.json", "w"), indent=1)
    print(r)


if __name__ == "__main__":
    main()
