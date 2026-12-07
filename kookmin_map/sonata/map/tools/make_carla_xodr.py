"""국민대 도로망(roads.json) → CARLA OpenDRIVE(kookmin.xodr).

1) host (GDAL 있음):  OSM(도로 중심선 way, 교차로 노드 공유) 작성
     python3 make_carla_xodr.py osm  lanelet2/roads.json carla/kookmin_roads.osm
2) sv 컨테이너 (carla 모듈): CARLA 내장 Osm2Odr(SUMO netconvert)로 교차로 형상까지 생성
     python3 make_carla_xodr.py xodr carla/kookmin_roads.osm carla/kookmin.xodr

좌표: xodr 관성좌표 = Autoware map 프레임(LocalCartesianUTM, 원점 = 중앙 광장, x 동 y 북)이 되도록
투영식을 "UTM52 를 원점만큼 평행이동"으로 준다. autoware_carla_interface 는 CARLA (x, y) → ROS (x, -y) 로
바꾸고 CARLA 는 xodr y 를 뒤집어 쓰므로, Lanelet2 지도와 CARLA 도로가 같은 자리에 놓인다.
"""
import math
import sys

LANE_W = 3.5
PROJ_TMPL = ("+proj=tmerc +lat_0=0 +lon_0=129 +k=0.9996 +x_0={x0:.3f} +y_0={y0:.3f} "
             "+ellps=WGS84 +units=m +no_defs")


def origin_utm(lat0, lon0):
    from osgeo import osr
    wgs = osr.SpatialReference(); wgs.ImportFromEPSG(4326); wgs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    utm = osr.SpatialReference(); utm.ImportFromEPSG(32652); utm.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    x, y, _ = osr.CoordinateTransformation(wgs, utm).TransformPoint(lon0, lat0)
    return x, y


def write_osm(roads_json, out):
    import os
    sys.path.insert(0, os.path.dirname(__file__))
    import make_lanelet2 as ml
    ml.load_roads(roads_json)                       # 회차 고리 끊기 등 Lanelet2 와 같은 전처리
    nodes, ways = {}, []
    jid = {j: 1000 + i for i, j in enumerate(ml.JUNCTIONS)}
    nid = 100000

    def node(pt):
        nonlocal nid
        j = ml.junction_at(pt)
        if j:
            k = jid[j]
            nodes[k] = ml.JUNCTIONS[j]
            return k
        nid += 1
        nodes[nid] = pt
        return nid

    for name, pts in ml.ROADS.items():
        p = ml.resample(pts, 4.0)
        p[0], p[-1] = pts[0], pts[-1]               # 교차로 중심 정확히 유지
        ways.append((name, [node(tuple(q)) for q in p]))
    L = ['<?xml version="1.0" encoding="UTF-8"?>', '<osm version="0.6" generator="kookmin make_carla_xodr.py">']
    for k, (x, y) in nodes.items():
        lon, lat, _ = ml.TO_LL.TransformPoint(x + ml.X_OFF, y + ml.Y_OFF)
        L.append(f'  <node id="{k}" lat="{lat:.9f}" lon="{lon:.9f}" version="1" visible="true"/>')
    for i, (name, ids) in enumerate(ways):
        L.append(f'  <way id="{i + 1}" version="1" visible="true">' + "".join(f'<nd ref="{n}"/>' for n in ids)
                 + f'<tag k="highway" v="residential"/><tag k="lanes" v="2"/><tag k="name" v="{name}"/>'
                 + '<tag k="maxspeed" v="20"/></way>')
    L.append("</osm>")
    open(out, "w").write("\n".join(L) + "\n")
    lon0, lat0, _ = ml.TO_LL.TransformPoint(ml.ORIGIN[0] + ml.X_OFF, ml.ORIGIN[1] + ml.Y_OFF)
    ox, oy = origin_utm(lat0, lon0)
    open(out + ".proj", "w").write(PROJ_TMPL.format(x0=500000.0 - ox, y0=-oy))
    print(f"osm: {len(nodes)} nodes, {len(ways)} ways → {out}")


def write_xodr(osm, out):
    import carla
    s = carla.Osm2OdrSettings()
    s.proj_string = open(osm + ".proj").read().strip()
    s.center_map = False
    s.use_offsets = False
    s.default_lane_width = LANE_W
    s.generate_traffic_lights = False
    s.set_osm_way_types(["residential"])
    xodr = carla.Osm2Odr.convert(open(osm).read(), s)
    open(out, "w").write(xodr)
    m = carla.Map("kookmin", xodr)                   # 서버 없이 지도 해석·검증
    wps = m.generate_waypoints(2.0)
    topo = m.get_topology()
    junc = {w.get_junction().id for w in wps if w.is_junction}
    xs = [w.transform.location.x for w in wps]
    ys = [w.transform.location.y for w in wps]
    print(f"xodr: {len(xodr) // 1024} KB, waypoints {len(wps)}, topology edges {len(topo)}, junctions {len(junc)}, "
          f"spawn points {len(m.get_spawn_points())}")
    print(f"  CARLA x {min(xs):.0f}..{max(xs):.0f}, y {min(ys):.0f}..{max(ys):.0f} (CARLA y = -map y)")
    lanes = sorted({(w.road_id, w.lane_id, round(w.lane_width, 2)) for w in wps})
    print(f"  driving lanes {len(lanes)}, widths {sorted({l[2] for l in lanes})}")


if __name__ == "__main__":
    {"osm": write_osm, "xodr": write_xodr}[sys.argv[1]](sys.argv[2], sys.argv[3])
