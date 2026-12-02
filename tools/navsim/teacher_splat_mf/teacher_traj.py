# 신규(2026-12-01): T1-G — 교사 행동 궤적(디코드 완료, teacher_ans_tuneheld.npz act)을 17 번째 후보 자세 (n,1,8,3) 로 만든다(실제·섞기).
"""docs/teacher_linked_splat_meanflow_20261201.md §2.2. 방위 = 직전 점(처음 원점)에서의 이동 방향, 이동 < 0.2 m 면 직전 방위(처음 0).
점검(판정 아님): 같은 규칙을 모델 16 후보 (x,y) 에 적용했을 때 저장 방위와의 |Δψ| 분포.
산출 --out npz: tokens(d 순서), log, poses_T (n,1,8,3), poses_S (n,1,8,3), shuf_rows, own_rows.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "epdms92"))
sys.path.insert(0, os.path.join(HERE, "..", "epdms92_lang"))
from common92 import SL, TS  # noqa: E402
import langfeat as LF  # noqa: E402

ANS = "results/navsim_epdms92_lang_20261130/teacher_ans_tuneheld.npz"


def heading_rule(xy):
    """xy (..., 8, 2) → ψ (..., 8)."""
    full = np.concatenate([np.zeros(xy.shape[:-2] + (1, 2)), xy], -2)
    out = np.zeros(xy.shape[:-1])
    prev = np.zeros(xy.shape[:-2])
    for t in range(8):
        dv = full[..., t + 1, :] - full[..., t, :]
        mv = np.hypot(dv[..., 0], dv[..., 1]) >= 0.2
        prev = np.where(mv, np.arctan2(dv[..., 1], dv[..., 0]), prev)
        out[..., t] = prev
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = SL.load_multi(TS.tune_dirs(0, "ext"), os.path.join(TS.W, "chains_ext.npz"), "tune", os.path.join(TS.W, "ego_infos_ext.npz"))
    A = dict(np.load(ANS))
    own = LF.own_index(d, A); shf = LF.shuffle_index(d, A)
    assert (A["tokens"][own] == d["tokens"]).all()
    assert not np.isnan(A["act"][own]).any(), "교사 행동 궤적 nan"
    mk = lambda rows: np.concatenate([A["act"][rows], heading_rule(A["act"][rows])[..., None]], -1)[:, None]
    PT, PS = mk(own), mk(shf)
    # 점검: 모델 후보 방위 재현
    dpsi = np.abs((heading_rule(d["poses"][..., :2]) - d["poses"][..., 2] + np.pi) % (2 * np.pi) - np.pi)
    chk = dict(median_deg=float(np.degrees(np.median(dpsi))), p90_deg=float(np.degrees(np.percentile(dpsi, 90))),
               p99_deg=float(np.degrees(np.percentile(dpsi, 99))), n=int(len(own)),
               shuffle_same_log=int((A["tokens"][shf] == d["tokens"]).sum()))
    print(json.dumps(chk), flush=True)
    np.savez(a.out, tokens=d["tokens"], log=d["log"], poses_T=PT, poses_S=PS, own_rows=own, shuf_rows=shf, check=json.dumps(chk))


if __name__ == "__main__":
    main()
