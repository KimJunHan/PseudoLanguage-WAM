"""CARLA 평지 월드에 지하주차장을 지상 평면으로 펼쳐 넣을 때: 주차장(parking_lot + 진입·진출 lanelet) 위에 놓인
건물 정육면체·소품을 지우고, 바닥판(ground)을 합친 지도 전체 범위로 다시 깐다.
  python3 make_carla_parking_props.py MAP_DIR SRC_PROPS.json   → MAP_DIR/carla_props.json  (sv 컨테이너 시스템 python3)
CARLA y = -지도 y. 정육면체 [x, y, z, yaw, 한 변 m, 건물 번호]."""
import sys, json, numpy as np, lanelet2, yaml
from lanelet2.io import Origin
from lanelet2.projection import UtmProjector
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union
D, src = sys.argv[1].rstrip("/") + "/", sys.argv[2]
o = yaml.safe_load(open(D + "map_projector_info.yaml"))["map_origin"]
m, _ = lanelet2.io.loadRobust(D + "lanelet2_map.osm", UtmProjector(Origin(o["latitude"], o["longitude"])))
geoms = [Polygon([(p.x, p.y) for p in g]) for g in m.polygonLayer if g.attributes["type"] == "parking_lot"]
for l in m.laneletLayer:
    if l.attributes["name"].startswith(("entry", "exit", "aisle", "conn")):
        geoms.append(Polygon([(p.x, p.y) for p in l.leftBound] + [(p.x, p.y) for p in l.rightBound][::-1]).buffer(0))
G = unary_union(geoms).buffer(2.0)
d = json.load(open(src)); n0 = (len(d["cubes"]), len(d["props"]))
hit = lambda x, y, r: G.intersects(Point(x, -y).buffer(r))
d["cubes"] = [c for c in d["cubes"] if not hit(c[0], c[1], c[4] * 0.71)]
d["props"] = [p for p in d["props"] if not hit(p[1], p[2], 1.0)]
P = np.array([(p.x, p.y) for p in m.pointLayer]); S, mg = 100.0, 30.0
x0, x1 = P[:, 0].min() - mg, P[:, 0].max() + mg; y0, y1 = -P[:, 1].max() - mg, -P[:, 1].min() + mg
d["ground"] = [[round(float(x), 1), round(float(y), 1), -S / 2 - 0.02, S] for x in np.arange(x0 + S / 2, x1 + S / 2, S) for y in np.arange(y0 + S / 2, y1 + S / 2, S)]
json.dump(d, open(D + "carla_props.json", "w"))
print(f"cubes {n0[0]}→{len(d['cubes'])}, props {n0[1]}→{len(d['props'])}, ground {len(d['ground'])}, 주차장 영역 {G.area:.0f} m²")
