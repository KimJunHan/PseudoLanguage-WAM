"""층별 기둥·벽(gpkg, EPSG:5186) → 지도 프레임 JSON (make_carla_3d.py 입력). slam venv (geopandas) 로 실행.
  B1·B2: ug2/B?/parking_t.gpkg (floor_from_template.py 가 층 지도와 같은 평면 이동을 적용한 것), B3: s5_vector/kookmin_parking_ug_v1_parking_reg.gpkg
  sonata/slam/.venv/bin/python sonata/hdmap/s9_carla3d/garage_obstacles.py OUT.json"""
import sys, json, math, numpy as np, geopandas as gpd
from pyproj import Transformer
H = "/workspace/sv/sonata/hdmap/"
SRC = {"B1": H + "ug2/B1/parking_t.gpkg", "B2": H + "ug2/B2/parking_t.gpkg", "B3": H + "s5_vector/kookmin_parking_ug_v1_parking_reg.gpkg"}
LAT0, LON0 = 37.611848630, 126.995243132
t2u = Transformer.from_crs("EPSG:5186", "EPSG:32652", always_xy=True); ox, oy = Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True).transform(LON0, LAT0)
loc = lambda x, y: (lambda u: (u[0] - ox, u[1] - oy))(t2u.transform(x, y))
out = {}
for F, f in SRC.items():
    P, Wl = [], []
    for g in gpd.read_file(f, layer="pillar").geometry:
        c = g.centroid; x, y = loc(c.x, c.y); P.append([round(x, 3), round(y, 3), round(float(np.clip(math.sqrt(g.area), 0.4, 1.0)), 3)])
    for g in gpd.read_file(f, layer="wall").geometry:
        r = g.minimum_rotated_rectangle; Q = np.array([loc(*q) for q in list(r.exterior.coords)[:4]]); e1, e2 = Q[1] - Q[0], Q[2] - Q[1]
        A, B = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1); c0 = Q.mean(0)
        Wl.append([round(c0[0], 3), round(c0[1], 3), round(float(np.linalg.norm(A)), 3), round(float(np.linalg.norm(B)), 3), round(math.atan2(A[1], A[0]), 4)])
    out[F] = dict(pillars=P, walls=Wl); print(F, "pillars", len(P), "walls", len(Wl))
json.dump(out, open(sys.argv[1], "w"))
