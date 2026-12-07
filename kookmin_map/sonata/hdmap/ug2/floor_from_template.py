"""야간·빈 주차장 bag 처럼 주차 차량이 적어 통로/주차면을 직접 못 뽑는 층: 같은 구조의 층(B3) 배치를 틀로 쓴다.
  1) 새 층 데이터(궤적·층 LAS·바닥 격자)를 기존 georef 로 평면 이동 (--shift dx dy; 궤적이 B3 통로 안에 가장 많이 들어가는 값)
  2) 통로 = B3 통로 ∩ (이 층 궤적 15 m 버퍼 ∩ 바닥이 관측된 곳)  ∪  이 층 궤적 2.5 m 버퍼 (경사로·층마다 다른 곳)
  3) 주차면 = B3 정렬 주차면 중 이 층에서 관측된 바닥 위(칸 면적 50% 이상), 이 층 기둥·벽과 안 겹치고, 궤적 1.5 m 안에 안 들어오는 칸
  python floor_from_template.py FLOOR_DIR T0 T1 TEMPLATE_AISLE.gpkg TEMPLATE_STALLS.gpkg --shift -0.5 -1.5
출력 FLOOR_DIR/{traj_5186_s.tum, level_5186_s.las, level_5186_s_floor.npz, aisle_t.gpkg, parking_t.gpkg}"""
import argparse, json, numpy as np, laspy, geopandas as gpd, shapely
from shapely.geometry import LineString
ap = argparse.ArgumentParser(); ap.add_argument("d"); ap.add_argument("t0", type=float); ap.add_argument("t1", type=float)
ap.add_argument("aisle"); ap.add_argument("stalls"); ap.add_argument("--shift", nargs=2, type=float, default=[0, 0]); ap.add_argument("--traj", default="ug2/georef_z/traj_5186.tum")
a = ap.parse_args(); D = a.d.rstrip("/") + "/"; dx, dy = a.shift; XO, YO = 199000.0, 556000.0
T = np.loadtxt(a.traj); T[:, 1] += dx; T[:, 2] += dy; np.savetxt(D + "traj_5186_s.tum", T, fmt="%.9f")
L = laspy.read(D + "level_5186.las"); L.x = np.asarray(L.x) + dx; L.y = np.asarray(L.y) + dy; L.write(D + "level_5186_s.las")
F = dict(np.load(D + "level_5186_floor.npz")); F["x0"] = F["x0"] + dx; F["y0"] = F["y0"] + dy; np.savez_compressed(D + "level_5186_s_floor.npz", **F)
t = T[:, 0] - T[0, 0]; k = (t >= a.t0) & (t <= a.t1); tr = LineString(T[k, 1:3] + [XO, YO])
# 관측된 바닥: 바닥 격자 observed 셀(1 m) → 다각형
obs = F["observed"]; cell = float(F["cell"]); import rasterio.features as rf
from shapely.geometry import shape
from affine import Affine
polys = [shape(g) for g, v in rf.shapes(obs.astype(np.uint8), mask=obs, transform=Affine(cell, 0, float(F["x0"]), 0, cell, float(F["y0"])))]
seen = shapely.union_all(polys).buffer(1.0).buffer(-1.0)
crs = gpd.read_file(a.aisle, layer="drivable").crs
tmpl = gpd.read_file(a.aisle, layer="drivable").to_crs(crs).geometry.union_all()
region = tr.buffer(15.0).intersection(seen)
aisle = tmpl.intersection(region).union(tr.buffer(2.5)).buffer(0.5).buffer(-0.5)
aisle = max(getattr(aisle, "geoms", [aisle]), key=lambda g: g.area) if aisle.geom_type == "MultiPolygon" else aisle
gpd.GeoDataFrame(geometry=[aisle], crs=crs).to_file(D + "aisle_t.gpkg", layer="drivable", driver="GPKG")
S = gpd.read_file(a.stalls, layer="parking_stall")
P = gpd.read_file(D + "parking.gpkg", layer="pillar"); Wl = gpd.read_file(D + "parking.gpkg", layer="wall")
obst = shapely.union_all(list(P.translate(dx, dy).geometry) + list(Wl.translate(dx, dy).geometry)) if len(P) + len(Wl) else None
near = tr.buffer(1.5); keep = []
for i, g in enumerate(S.geometry):
    if g.intersection(seen).area < 0.5 * g.area: continue
    if obst is not None and g.intersects(obst): continue
    if g.intersects(near) or g.intersection(aisle).area > 0.2 * g.area: continue
    keep.append(i)
out = S.iloc[keep].reset_index(drop=True)
out.to_file(D + "parking_t.gpkg", layer="parking_stall", driver="GPKG")
for lyr, g in (("pillar", P), ("wall", Wl)): g.translate(dx, dy).to_file(D + "parking_t.gpkg", layer=lyr, driver="GPKG")
print(f"{D}: 통로 {aisle.area:.0f} m² (틀 B3 {tmpl.area:.0f}), 주차면 {len(out)}/{len(S)} (관측 바닥·기둥·궤적 조건), 이동 ({dx},{dy})")
