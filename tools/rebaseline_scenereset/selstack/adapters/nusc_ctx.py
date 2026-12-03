# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02 18:5x): 데이터셋 공통 선택 스택 — nuScenes 지도(mf)·교사 답(lf, 섞기 대조 lfS) 묶음(사용자 18:2x: 특징 묶음 = NAVSIM ag + map + lang).
"""입력: D_s{s}_{split}.npz(adapters/nusc.py, 사슬 순서), 예측 지도 nusc_map/map_s{s}_{split}.npz(dump_nusc_map.py, 라이다 좌표),
      교사 답 nusc_lang/teacher_ans_{split}.npz(nusc_teacher_ans.py, 이미 x 전진 좌표).
계산: ctxfeat.map_block / lang_block(NAVSIM mapfeat92·langfeat 과 비트 동일한 일반화판, parity_ctxfeat.py).
  지도 꺾은선은 후보와 같은 회전(adapters/nusc.ROT: 라이다 y 전진 → x 전진)을 먼저 적용하고 변환 행렬은 단위 행렬로 둔다.
  자차 상자 = adapters/nusc.RECT(ag 묶음과 같음), 자차 속력 = D ego[:, 3:5].
  lfS = 장면 단위 고정점 없는 순열로 다른 장면의 교사 답을 쓴 대조(NAVSIM langfeat.shuffle_index 와 같은 규칙, seed 0).
산출 results/rebaseline_scenereset_20261203/selstack/nusc/CTX_s{s}_{split}.npz: tokens, mf (n,16,11), lf (n,16,38), lfS (n,16,38).
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
from tools.rebaseline_scenereset.selstack import ctxfeat as CF  # noqa: E402
from tools.rebaseline_scenereset.selstack.adapters import nusc as NA  # noqa: E402

MAPD = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/selstack/nusc_map")
LANGD = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/selstack/nusc_lang")


def build(seed, split):
    t0 = time.time()
    z = np.load(os.path.join(NA.OUT, f"D_s{seed}_{split}.npz"))
    toks = z["tokens"].astype(str); n = len(toks)
    poses = z["poses"].astype(np.float64)
    m = np.load(os.path.join(MAPD, f"map_s{seed}_{split}.npz"))
    mi = {t: i for i, t in enumerate(m["tokens"].astype(str))}
    ix = np.array([mi[t] for t in toks])
    mp = NA.ROT(m["map_pts"][ix].astype(np.float64)).astype(np.float32)
    l2e = np.repeat(np.eye(4)[None], n, 0)
    mf = CF.map_block(poses[..., :2], mp, m["map_scores"][ix], m["map_labels"][ix].astype(np.int64), l2e)
    A = dict(np.load(os.path.join(LANGD, f"teacher_ans_{split}.npz")))
    ai = {t: i for i, t in enumerate(A["tokens"].astype(str))}
    own = np.array([ai[t] for t in toks])
    v0 = np.hypot(z["ego"][:, 3], z["ego"][:, 4])
    lf = CF.lang_block(poses, v0, A, own, NA.RECT)
    shuf = CF.shuffle_index(z["log"].astype(str), own, seed=0)
    if (A["tokens"][shuf] == A["tokens"][own]).any():
        raise RuntimeError("섞기 대조에 고정점")
    lfS = CF.lang_block(poses, v0, A, shuf, NA.RECT)
    np.savez(os.path.join(NA.OUT, f"CTX_s{seed}_{split}.npz"), tokens=z["tokens"], mf=mf, lf=lf, lfS=lfS,
             map_names=np.array(CF.MAP_NAMES), lang_names=np.array(CF.LANG_NAMES))
    print(f"[ctx] s{seed} {split}: n {n}, mf 평균 {dict(zip(CF.MAP_NAMES, np.round(mf.reshape(-1, CF.MF).mean(0), 2)))}, "
          f"lf act_ade 평균 {float(lf[..., CF.LANG_NAMES.index('act_ade')].mean()):.2f} (섞기 {float(lfS[..., CF.LANG_NAMES.index('act_ade')].mean()):.2f}), "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--split", required=True)
    a = ap.parse_args()
    build(a.seed, a.split)
