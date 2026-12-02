# 수정(2026-11-17): 새 파일 — 뱅크 초기화 진단: 두 EPDMS csv(기준선 vs 비교)의 평균 행·하위 지표 차이와 장면별 짝 차이의 부트스트랩 95% CI.
#   사용: python compare_epdms.py <base_epdms_dir> <cmp_epdms_dir> [label]
import glob
import sys

import numpy as np
import pandas as pd


def load(d):
    f = sorted(glob.glob(f"{d}/*.csv"))[-1]
    df = pd.read_csv(f, index_col=0)
    return df[df.token != "average_all_frames"].set_index("token"), df[df.token == "average_all_frames"].iloc[0], f


b, bavg, bf = load(sys.argv[1])
c, cavg, cf = load(sys.argv[2])
lab = sys.argv[3] if len(sys.argv) > 3 else ""
assert set(b.index) == set(c.index), "token 불일치"
c = c.loc[b.index]
cols = [k for k in b.columns if k not in ("valid",)]
print(f"## {lab}\nbase={bf}\ncmp ={cf}\n")
print("| metric | base | cmp | delta |\n|---|---|---|---|")
for k in cols:
    print(f"| {k} | {float(bavg[k]):.4f} | {float(cavg[k]):.4f} | {float(cavg[k]) - float(bavg[k]):+.4f} |")
d = (c.score.astype(float) - b.score.astype(float)).values
rng = np.random.default_rng(0)
bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
print(f"\nscenes={len(d)}  paired mean ΔEPDMS={d.mean():+.4f}  95% bootstrap CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]  "
      f"scenes with score changed={int((np.abs(d) > 1e-9).sum())}  better={int((d > 1e-9).sum())} worse={int((d < -1e-9).sum())}")
