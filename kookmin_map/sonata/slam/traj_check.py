"""INS 궤적·RTK 품질 확인 → 항공사진 위 미리보기 (host python3: GDAL·PIL).

    python3 traj_check.py EXTRACT_DIR preview.png
색: RTK fixed(4) 초록 · float(5) 노랑 · 그 외 빨강 (ARN_RAW_GNSSB fixed_type, nav 시각에 최근접 매칭)
"""
import subprocess
import sys

import numpy as np
from osgeo import osr
from PIL import Image, ImageDraw

X_OFF, Y_OFF = 199000.0, 556000.0
ORTHO = "/home/user/sv/sonata/map/kookmin_ortho_5186.tif"

d = sys.argv[1]
nav = np.load(f"{d}/nav.npz")["nav"]
g = np.load(f"{d}/gnss.npz")["gnss"]
wgs = osr.SpatialReference(); wgs.ImportFromEPSG(4326); wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
k = osr.SpatialReference(); k.ImportFromEPSG(5186); k.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
T = osr.CoordinateTransformation(wgs, k)
nav = nav[::10]                                                  # 10 Hz
xy = np.array(T.TransformPoints(np.c_[nav[:, 3], nav[:, 2]]))[:, :2] - [X_OFF, Y_OFF]
gi = np.clip(np.searchsorted(g[:, 0], nav[:, 0]), 0, len(g) - 1)
fx = g[gi, 7]
dist = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
dur = nav[-1, 0] - nav[0, 0]
print(f"duration {dur:.0f} s, path {dist[-1] / 1000:.2f} km, mean speed {dist[-1] / dur * 3.6:.1f} km/h")
for v, name in [(4, "RTK fixed"), (5, "RTK float")]:
    print(f"  {name}: {np.mean(fx == v):.1%}")
print(f"  other: {np.mean((fx != 4) & (fx != 5)):.1%}   h_acc median {np.median(g[:, 4]):.3f} m, p95 {np.percentile(g[:, 4], 95):.3f} m")
print(f"  extent x {xy[:, 0].min():.0f}..{xy[:, 0].max():.0f}, y {xy[:, 1].min():.0f}..{xy[:, 1].max():.0f} (5186 - offset)")
np.savetxt(f"{d}/traj_5186.csv", np.c_[nav[:, 0], xy + [X_OFF, Y_OFF], nav[:, 4], nav[:, 10], fx], delimiter=",",
           header="t,x5186,y5186,h,yaw,fixed", fmt="%.3f")
x0, y0 = xy.min(0) - 40
x1, y1 = xy.max(0) + 40
r = 0.4
tmp = sys.argv[2] + ".base.png"
subprocess.run(["gdal_translate", "-q", "-projwin", str(x0 + X_OFF), str(y1 + Y_OFF), str(x1 + X_OFF), str(y0 + Y_OFF),
                "-tr", str(r), str(r), "-of", "PNG", ORTHO, tmp], check=True)
im = Image.open(tmp).convert("RGB")
dr = ImageDraw.Draw(im)
P = lambda p: ((p[0] - x0) / r, (y1 - p[1]) / r)
col = {4: (0, 255, 0), 5: (255, 220, 0)}
for a, b, f in zip(xy[:-1], xy[1:], fx[1:]):
    dr.line([P(a), P(b)], fill=col.get(int(f), (255, 0, 0)), width=3)
dr.text(P(xy[0]), "START", fill=(255, 255, 255))
im.save(sys.argv[2])
