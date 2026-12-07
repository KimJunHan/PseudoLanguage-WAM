"""전체 지도 벡터 GPKG 를 정사영상 crop 위에 그려 검수용 PNG + 궤적 위 확대창 생성 (sv 컨테이너에서 실행)."""
import sys, json, numpy as np, geopandas as gpd, pyogrio
from PIL import Image, ImageDraw
ext, ortho, gpkg, traj, out = sys.argv[1:6]
e = json.load(open(ext)); W, H = e["W"], e["H"]; cell = (e["x1"] - e["x0"]) / W
b = Image.open(ortho).convert("RGB"); d = ImageDraw.Draw(b)
col = {"lane_divider": (255, 255, 0), "road_boundary": (255, 120, 0), "stop_line": (255, 0, 0), "crosswalk": (255, 0, 255), "crosswalk_stripe": (200, 0, 200), "marking_other": (0, 255, 0)}
stats = {}
for l in [x[0] for x in pyogrio.list_layers(gpkg)]:
    df = gpd.read_file(gpkg, layer=l); stats[l] = (len(df), round(float(df.length.sum()), 1))
    for geom in df.geometry:
        for gg in (geom.geoms if hasattr(geom, "geoms") else [geom]):
            xy = np.asarray(gg.exterior.coords if gg.geom_type == "Polygon" else gg.coords)
            d.line([((x - e["x0"]) / cell, (e["y1"] - y) / cell) for x, y in xy[:, :2]], fill=col.get(l, (0, 200, 255)), width=2)
b.save(f"{out}.png")
T = np.loadtxt(traj); P = T[:, 1:3] + np.array([199000.0, 556000.0])   # traj 는 축약 좌표
for k, frac in enumerate((0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)):
    x, y = P[int(len(P) * frac)]; cx, cy = int((x - e["x0"]) / cell), int((e["y1"] - y) / cell)
    b.crop((cx - 300, cy - 300, cx + 300, cy + 300)).resize((900, 900)).save(f"{out}_z{k}.png")
print(stats)
