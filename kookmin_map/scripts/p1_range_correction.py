#!/usr/bin/env python3
"""해결안(문제 1, 남는 −6 % 편향): 거리 의존 사후 보정. Ẑ/Z = a + b·Ẑ 를 학습 지점에서 맞추고, 보정 Z' = Ẑ / (a + b·Ẑ).
일반화 검증 = leave-one-site-out (한 지점을 빼고 맞춘 식을 그 지점에 적용). 보정 조건 B(맞는 calib) 행만 사용.
  python3 scripts/p1_range_correction.py logs/p1k.csv"""
import sys
import numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "logs/p1k.csv")
d = d[(d.cond == "B") & d.ratio.notna()].copy(); d["sid"] = d.rig + "/" + d.road + d.site.astype(str)
rows = []
for sid in sorted(d.sid.unique()):
    tr, te = d[d.sid != sid], d[d.sid == sid]
    b, a = np.polyfit(tr.det_depth, tr.ratio, 1)
    zc = te.det_depth / (a + b * te.det_depth)
    rows.append(dict(site=sid, n=len(te), before_bias=te.ratio.mean() - 1, before_mae=(te.ratio - 1).abs().mean(),
                     after_bias=(zc / te.gt_depth).mean() - 1, after_mae=(zc / te.gt_depth - 1).abs().mean(),
                     far_before=(te.ratio[te.gt_depth > 30] - 1).mean(), far_after=(zc / te.gt_depth - 1)[te.gt_depth > 30].mean()))
r = pd.DataFrame(rows); pd.set_option("display.width", 160)
print((r.set_index("site") * 1).round(3).to_string())
print("\n평균  편향 %+.3f → %+.3f   |오차| %.3f → %.3f   30 m 넘는 곳 편향 %+.3f → %+.3f" % (
    r.before_bias.mean(), r.after_bias.mean(), r.before_mae.mean(), r.after_mae.mean(), r.far_before.mean(), r.far_after.mean()))
b, a = np.polyfit(d.det_depth, d.ratio, 1); print(f"전체 적합: Ẑ/Z = {a:.4f} + {b:.5f}·Ẑ")
