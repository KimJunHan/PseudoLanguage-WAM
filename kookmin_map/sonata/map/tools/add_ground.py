#!/usr/bin/env python3
"""CARLA 월드 바닥판: OpenDRIVE 독립 월드는 도로 밖이 허공이라 예각 교차로의 넓은 회전(연결 lanelet 베지어)이나
차로 이탈 시 차가 추락한다. 지도 범위를 덮는 큰 정육면체(윗면 z=-0.02)를 props 파일의 "ground" 로 추가한다.
  python3 tools/add_ground.py lanelet2  carla/buildings.json [~/autoware_data/maps/Kookmin_carla/carla_props.json ...]
  (lanelet2 폴더의 lanelet2_map.osm + map_projector_info.yaml 로 지도 범위를 구한다)"""
import json, sys, os, re, numpy as np, pyproj
import xml.etree.ElementTree as ET
ldir, out = sys.argv[1], sys.argv[2:]
info = open(os.path.join(ldir, "map_projector_info.yaml")).read()
lat0 = float(re.search(r"latitude:\s*([-\d.]+)", info).group(1)); lon0 = float(re.search(r"longitude:\s*([-\d.]+)", info).group(1))
tf = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:32652", always_xy=True); ox, oy = tf.transform(lon0, lat0)
root = ET.parse(os.path.join(ldir, "lanelet2_map.osm")).getroot()
pts = np.array([tf.transform(float(n.get("lon")), float(n.get("lat"))) for n in root.findall("node")]) - (ox, oy)
S = 100.0; margin = 30.0
x0, x1 = pts[:, 0].min() - margin, pts[:, 0].max() + margin
y0, y1 = -pts[:, 1].max() - margin, -pts[:, 1].min() + margin        # CARLA y = -map y
ground = [[round(float(x), 1), round(float(y), 1), -S / 2 - 0.02, S] for x in np.arange(x0 + S / 2, x1 + S / 2, S) for y in np.arange(y0 + S / 2, y1 + S / 2, S)]
for p in out:
    d = json.load(open(p)); d["ground"] = ground; json.dump(d, open(p, "w"))
print(f"ground slabs {len(ground)} ({S:.0f} m) x {x0:.0f}..{x1:.0f} y {y0:.0f}..{y1:.0f} → {out}")
