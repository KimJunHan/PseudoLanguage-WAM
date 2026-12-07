"""지하주차장 레이어 확인용 그림: 층 라벨 BEV 위에 통로·주차면·기둥·벽.  sv 컨테이너 venv:
  overlay_parking.py level.las vectors.gpkg parking.gpkg OUT.png"""
import sys, numpy as np, laspy, geopandas as gpd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
las = laspy.read(sys.argv[1]); XO, YO = 199000, 556000
x, y, c = np.asarray(las.x) - XO, np.asarray(las.y) - YO, np.asarray(las.classification)
cell = 0.15; x0, y0 = x.min(), y.min(); W, H = int((x.max() - x0) / cell) + 1, int((y.max() - y0) / cell) + 1
ix = ((x - x0) / cell).astype(int); iy = (H - 1 - (y - y0) / cell).astype(int)
v = np.zeros((5, H, W), np.int32); np.add.at(v, (c.astype(int), iy, ix), 1); lab = v.argmax(0)
img = np.ones((H, W, 3)); img[lab == 1] = (0.78, 0.78, 0.78); img[lab == 2] = (0.78, 0.78, 0.78); img[lab == 3] = (0.95, 0.75, 0.55); img[lab == 4] = (0.55, 0.62, 0.85); img[v.sum(0) == 0] = 1
ext = [x0, x0 + W * cell, y0, y0 + H * cell]
def L(path, ly):
    try: g = gpd.read_file(path, layer=ly); g["geometry"] = g.translate(-XO, -YO); return g
    except Exception: return None
fig, ax = plt.subplots(figsize=(18, 13)); ax.imshow(img, extent=ext)
d = L(sys.argv[2], "drivable"); d is not None and d.plot(ax=ax, facecolor="none", edgecolor="#1c7ed6", lw=1.0)
st = L(sys.argv[3], "parking_stall")
if st is not None:
    st[st.occupied == 1].plot(ax=ax, facecolor="#e03131", alpha=0.35, edgecolor="#a51111", lw=0.4)
    st[st.occupied == 0].plot(ax=ax, facecolor="#2f9e44", alpha=0.35, edgecolor="#1b6e2d", lw=0.4)
for ly, col in (("pillar", "k"), ("wall", "#5f3dc4")):
    g = L(sys.argv[3], ly); g is not None and len(g) and g.plot(ax=ax, color=col, lw=0.5)
ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_title("aisle (blue outline), stalls occupied (red) / empty (green), pillars (black), walls (purple)")
fig.savefig(sys.argv[4], dpi=70, bbox_inches="tight"); print("saved", sys.argv[4])
