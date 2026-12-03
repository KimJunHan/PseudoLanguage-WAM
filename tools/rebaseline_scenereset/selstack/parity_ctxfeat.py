# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02 18:4x): tools/selstack/ctxfeat.py(지도·교사 답 묶음 일반화판) 의 NAVSIM 비트 동일성 검사(CPU).
"""NAVSIM 최종 산출의 mapfeat.npz(mf) 와 langfeat.lang_features(lf) 를 ctxfeat.map_block / lang_block 으로 다시 만들어 비트 비교.
사용(navsim env): $NAVSIM_PY tools/selstack/parity_ctxfeat.py --seed 0 --split navtest --out results/rebaseline_scenereset_20261203/selstack/parity_navsim
"""
import argparse
import json
import os
import pickle  # noqa: F401
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
NV = os.path.join(ROOT, "tools", "navsim")
for sub in ("epdms91", "epdms92", "epdms92_lang", "epdms90", "ec_consistency"):
    sys.path.insert(0, os.path.join(NV, sub))
sys.path.insert(0, ROOT)
import apply_ec_split as AE  # noqa: E402
from switch_lib import C  # noqa: E402
import langfeat as LF  # noqa: E402
from tools.rebaseline_scenereset.selstack import ctxfeat as CF  # noqa: E402

EV = os.path.join(ROOT, "evaluation/grpo_navsim_safe_20261116")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--split", choices=["navtest", "navhard"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tag = f"full_s{a.seed}" + ("_navhard" if a.split == "navhard" else "")
    st = json.load(open(os.path.join(EV, f"{tag}_safetyfilter_ec_agswitch", "apply_stats.json")))
    z = np.load(os.path.join(st["modes_dir"], "modes.npz"))
    mz = np.load(os.path.join(st["modes_dir"], "mapfeat.npz"))
    mf = CF.map_block(z["modes16"], z["map_pts"], z["map_scores"], z["map_labels"], z["lidar2ego"])
    map_eq = bool(np.array_equal(mf, mz["mf"]))
    d = C.load_modes_only(st["modes_dir"])
    toks = [str(t) for t in d["tokens"]]
    infos = "data/infos/navsim_20261019/navsim_navtest.pkl" if a.split == "navtest" else "data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl"
    rec = AE.infos_table(os.path.join(ROOT, infos))
    D = dict(tokens=np.array(toks), poses=d["poses16"].astype(np.float64), ego=np.stack([rec[t][0] for t in toks]))
    A = dict(np.load(st["lang_ans"]))
    own = LF.own_index(D, A)
    lf_old = LF.lang_features(D, own, A)
    lf_new = CF.lang_block(D["poses"], np.hypot(D["ego"][:, 3], D["ego"][:, 4]), A, own, (LF.XA, LF.XB, LF.HW))
    lang_eq = bool(np.array_equal(lf_old, lf_new))
    res = dict(seed=a.seed, split=a.split, n=len(toks), map_bit_identical=map_eq, lang_bit_identical=lang_eq,
               map_maxdiff=float(np.abs(mf - mz["mf"]).max()), lang_maxdiff=float(np.abs(lf_old - lf_new).max()))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"parity_ctxfeat_{a.split}_s{a.seed}.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)
    if not (map_eq and lang_eq):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
