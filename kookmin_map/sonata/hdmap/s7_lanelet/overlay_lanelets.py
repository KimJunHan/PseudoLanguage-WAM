"""lanelet 보정 전/후 + 라이다 연석선을 정사영상 위에 (sv 컨테이너).  python overlay_lanelets.py bev.json ortho_crop.png vectors.gpkg lanelets.gpkg traj.tum out_prefix"""
import sys, json, numpy as np, geopandas as gpd
from PIL import Image, ImageDraw
ext, ortho, vg, lg, traj, out = sys.argv[1:7]
e = json.load(open(ext)); cell = (e["x1"] - e["x0"]) / e["W"]; b = Image.open(ortho).convert("RGB"); d = ImageDraw.Draw(b)
def draw(gdf, col, w):
    for geom in gdf.geometry:
        for gg in (geom.geoms if hasattr(geom, "geoms") else [geom]):
            xy = np.asarray(gg.exterior.coords if gg.geom_type == "Polygon" else gg.coords); d.line([((x - e["x0"]) / cell, (e["y1"] - y) / cell) for x, y in xy[:, :2]], fill=col, width=w)
rb = gpd.read_file(vg, layer="road_boundary"); draw(rb[rb["kind"] == "curb"], (255, 120, 0), 2); draw(rb[rb["kind"] == "obstacle"], (255, 0, 0), 2)
for part, col in (("left_orig", (0, 0, 255)), ("right_orig", (0, 0, 255)), ("left", (0, 255, 255)), ("right", (0, 255, 255))): draw(gpd.read_file(lg, layer=part), col, 2)
b.save(out + ".png"); T = np.loadtxt(traj); P = T[:, 1:3] + [199000, 556000]; t = T[:, 0] - T[0, 0]
tiles = []
for sec in (40, 120, 230, 330, 470, 700):
    x, y = P[np.argmin(np.abs(t - sec))]; cx, cy = int((x - e["x0"]) / cell), int((e["y1"] - y) / cell); tiles.append(b.crop((cx - 300, cy - 300, cx + 300, cy + 300)))
o = Image.new("RGB", (1830, 1220)); [o.paste(im, ((i % 3) * 610, (i // 3) * 610)) for i, im in enumerate(tiles)]; o.save(out + "_grid.png")
