"""HD map(GPKG + Lanelet2 OSM) → HiP-AD Bench2Drive 형식 map_infos pkl (b2d_map_infos.pkl 과 같은 구조).
HiP-AD(bench2drive_dataset.get_map_info) 는 **타운 단위** 지도(월드 좌표 polyline + 타입)를 들고 있다가 프레임마다
info 의 world2lidar 로 point_cloud_range(x ±15, y ±30) 안을 잘라 쓰고, 20점 resample 은 파이프라인에서 한다.
따라서 프레임별 map_annos 를 미리 만들 필요가 없고, 월드 좌표(EPSG:5186 축약)의 타운 지도를 한 번 만들면 된다.
  sonata/slam/.venv/bin/python make_map_infos.py OUT.pkl [--gpkg a.gpkg] [--osm lanelet2_map.osm --osm_crs EPSG:32652 --osm_origin lat lon]
                                                  [--las labeled.las (z 보간용)] [--town Kookmin]
타입 매핑 (HiP-AD 학습 클래스는 Broken/Solid/SolidSolid/Center; 나머지는 확장 타입으로 저장되며 map_class_names 를 늘리지 않으면 무시됨):
  lanelet 중심선 → Center,  lanelet 좌/우 경계 & GPKG lane_divider → Solid (dashed 속성이면 Broken),
  road_boundary → Curb,  crosswalk → Crosswalk,  stop_line → StopLine
구조: {town: {lane_types, lane_points[(N,3)], lane_sample_points[(M,3)], lane_ids[[uid,0]], lane_topos[[[succ,0],...]],
             trigger_volumes_points[], trigger_volumes_types[], trigger_volumes_sample_points[]}}
with_connect_lane=True 경로에서 topos 가 빈 요소는 버려지므로 후속이 없으면 [[-1,0]] 을 넣는다."""
import argparse, pickle, json, xml.etree.ElementTree as ET, numpy as np
from pyproj import Transformer
from shapely.geometry import LineString
from scipy.spatial import cKDTree
X_OFF, Y_OFF = 199000.0, 556000.0
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--gpkg"); ap.add_argument("--osm"); ap.add_argument("--osm_crs", default="EPSG:32652")
ap.add_argument("--osm_origin", nargs=2, type=float, default=[37.611848630, 126.995243132]); ap.add_argument("--las"); ap.add_argument("--town", default="Kookmin")
ap.add_argument("--step", type=float, default=1.0); ap.add_argument("--sample_step", type=float, default=5.0)
a = ap.parse_args()
# z 보간: 라벨 LAS 의 ground 점 (없으면 0)
ztree = None
if a.las:
    import laspy; las = laspy.read(a.las); g = np.asarray(las.classification) == 1
    gx, gy, gz = np.asarray(las.x)[g] - X_OFF, np.asarray(las.y)[g] - Y_OFF, np.asarray(las.z)[g]
    sub = np.random.default_rng(0).choice(len(gx), min(len(gx), 2_000_000), replace=False); ztree = cKDTree(np.c_[gx[sub], gy[sub]]); gzs = gz[sub]
def with_z(xy):
    if ztree is None: return np.c_[xy, np.zeros(len(xy))]
    d, i = ztree.query(xy, k=8); w = 1 / (d + 0.05); return np.c_[xy, (gzs[i] * w).sum(1) / w.sum(1)]
def resample(xy, step=None, n=None):
    ls = LineString(xy); n = n or max(2, int(ls.length / step) + 1)
    return np.array([ls.interpolate(s).coords[0][:2] for s in np.linspace(0, ls.length, n)])
types, points, samples, ids, topos = [], [], [], [], []
uid = [0]
def add(xy, typ, succ=None):
    if len(xy) < 2 or LineString(xy).length < 1.0: return None
    uid[0] += 1; types.append(typ); points.append(with_z(resample(xy, a.step)).astype(np.float64)); samples.append(with_z(resample(xy, a.sample_step)).astype(np.float64))
    ids.append([uid[0], 0]); topos.append(succ if succ else [[-1, 0]]); return uid[0]
# --- Lanelet2 OSM: 중심선(Center) + 경계선(Solid/Broken), 후속 관계
if a.osm:
    root = ET.parse(a.osm).getroot(); tr = Transformer.from_crs("EPSG:4326", "EPSG:5186", always_xy=True)
    nodes = {}
    for n in root.iter("node"):
        x, y = tr.transform(float(n.get("lon")), float(n.get("lat"))); nodes[n.get("id")] = (x - X_OFF, y - Y_OFF)
    ways = {}
    for w in root.iter("way"):
        ways[w.get("id")] = (np.array([nodes[nd.get("ref")] for nd in w.findall("nd")]), {t.get("k"): t.get("v") for t in w.findall("tag")})
    lanelets = []
    for r in root.iter("relation"):
        tags = {t.get("k"): t.get("v") for t in r.findall("tag")}
        if tags.get("type") != "lanelet": continue
        L = Rr = None
        for m in r.findall("member"):
            if m.get("role") == "left": L = m.get("ref")
            if m.get("role") == "right": Rr = m.get("ref")
        if L is None or Rr is None: continue
        lxy, rxy = ways[L][0], ways[Rr][0]; n = max(len(lxy), len(rxy), int(LineString(lxy).length / a.step) + 2)
        ls, rs = resample(lxy, n=n), resample(rxy, n=n)
        lanelets.append(dict(id=r.get("id"), name=tags.get("name", ""), center=(ls + rs) / 2, left=lxy, right=rxy, ltag=ways[L][1], rtag=ways[Rr][1]))
    # 후속: 이 lanelet 중심선 끝점과 다른 lanelet 시작점이 0.5 m 이내
    starts = np.array([l["center"][0] for l in lanelets]); kd = cKDTree(starts)
    center_uid = {}
    for l in lanelets:
        l["succ_idx"] = [j for j in kd.query_ball_point(l["center"][-1], 0.5) if lanelets[j] is not l]
    for l in lanelets: center_uid[l["id"]] = uid[0] + 1; add(l["center"], "Center")
    for l in lanelets:
        topos[center_uid[l["id"]] - 1] = [[center_uid[lanelets[j]["id"]], 0] for j in l["succ_idx"]] or [[-1, 0]]
    seen = set()
    for l in lanelets:
        for key, xy, tag in (("l", l["left"], l["ltag"]), ("r", l["right"], l["rtag"])):
            k = (round(xy[0][0], 1), round(xy[0][1], 1), round(xy[-1][0], 1), round(xy[-1][1], 1))
            if k in seen: continue
            seen.add(k); sub = tag.get("subtype", ""); add(xy, "Broken" if "dashed" in sub else "Solid")
    print(f"OSM: lanelets {len(lanelets)} → Center {len(lanelets)}, 경계선 {len(seen)}")
# --- GPKG
if a.gpkg:
    import geopandas as gpd, pyogrio
    tmap = {"lane_divider": "Solid", "road_boundary": "Curb", "crosswalk": "Crosswalk", "stop_line": "StopLine", "marking_other": "Marking"}
    for layer in [l[0] for l in pyogrio.list_layers(a.gpkg)]:
        if layer not in tmap: continue
        g = gpd.read_file(a.gpkg, layer=layer); n0 = len(types)
        for _, row in g.iterrows():
            geom = row.geometry; xy = np.asarray(geom.exterior.coords if geom.geom_type == "Polygon" else geom.coords)[:, :2] - [X_OFF, Y_OFF]
            typ = tmap[layer]
            if layer == "lane_divider" and str(row.get("dashed", "")).lower() in ("1", "true", "yes"): typ = "Broken"
            add(xy, typ)
        print(f"GPKG {layer}: {len(types) - n0}")
info = {a.town: dict(lane_types=types, lane_points=points, lane_sample_points=samples, lane_ids=ids, lane_topos=topos,
                     trigger_volumes_points=[], trigger_volumes_types=[], trigger_volumes_sample_points=[],
                     crs="EPSG:5186 shifted (x-199000, y-556000)", version="auto")}
pickle.dump(info, open(a.out, "wb"))
from collections import Counter; print(a.out, dict(Counter(types)))
