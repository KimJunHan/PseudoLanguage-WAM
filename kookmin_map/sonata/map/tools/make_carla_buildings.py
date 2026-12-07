"""국민대(및 도로 주변) 건물 → CARLA 에 놓을 정육면체 목록(buildings.json).

CARLA 0.9.15 는 실행 중에 임의 메시를 만들 수 없고, static.prop.mesh 는 균일 배율(scale)만 받는다.
그래서 건물 외벽을 따라 한 변 s 인 정육면체(/Engine/BasicShapes/Cube, 1 m)를 늘어놓고 높이만큼 쌓는다.
정육면체 바깥 면이 건물 외곽선에 오도록 s/2 안쪽 선(음의 버퍼) 위에 배치하고, 벽 방향으로 회전시킨다.
카메라에는 외벽만 보이면 되므로 내부는 비워 둔다 (액터 수 절약).
각 cube = [x, y, z, yaw, s, 건물 번호]; 건물별 kmu 여부로 외벽 텍스처(국민대풍/일반)를 고른다 (patch_carla_interface.py).

좌표: EPSG:5186 → 위경도 → UTM52 - 원점(make_lanelet2.ORIGIN) = Autoware map 프레임, CARLA 는 y 반전.

    QT_QPA_PLATFORM=offscreen python3 make_carla_buildings.py carla/buildings.json [--near 40]
"""
import json
import math
import os
import sys

from qgis.core import QgsApplication, QgsGeometry, QgsPointXY, QgsVectorLayer
from osgeo import osr

sys.path.insert(0, os.path.dirname(__file__))
import make_lanelet2 as ml  # noqa: E402

D = "/home/user/sv/sonata/map/kookmin/"
S_MAX, S_MIN = 10.0, 3.0      # 정육면체 한 변 [m]
FLOOR_H = 3.5                 # 높이 속성 없을 때 층고
DEFAULT_H = 10.0
FENCE_MESH = "/Game/Carla/Static/Fence/SM_WireFence.SM_WireFence"   # 철망 펜스, 길이 2.79 m·높이 3.3 m
FENCE_LEN, FENCE_SCALE = 2.79, 1.3


def main():
    out = sys.argv[1]
    near = float(sys.argv[sys.argv.index("--near") + 1]) if "--near" in sys.argv else 40.0
    ml.load_roads("/home/user/sv/sonata/map/lanelet2/roads.json")
    app = QgsApplication([], False)
    app.initQgis()
    # 5186 → UTM52 (Autoware LocalCartesianUTM 과 같은 투영)
    s5186 = osr.SpatialReference(); s5186.ImportFromEPSG(5186); s5186.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    utm = osr.SpatialReference(); utm.ImportFromEPSG(32652); utm.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    T = osr.CoordinateTransformation(s5186, utm)
    ox, oy, _ = T.TransformPoint(ml.ORIGIN[0] + ml.X_OFF, ml.ORIGIN[1] + ml.Y_OFF)

    def to_map(x, y):
        u, v, _ = T.TransformPoint(x, y)
        return u - ox, v - oy

    roads = QgsGeometry.unaryUnion([QgsGeometry.fromPolylineXY([QgsPointXY(x + ml.X_OFF, y + ml.Y_OFF) for x, y in p])
                                    for p in ml.ROADS.values()]).buffer(near, 8)
    road_core = QgsGeometry.unaryUnion([QgsGeometry.fromPolylineXY([QgsPointXY(x + ml.X_OFF, y + ml.Y_OFF) for x, y in p])
                                        for p in ml.ROADS.values()]).buffer(ml.LANE_W + 1.5, 8)   # 차로 + 여유
    kmu = {f["A5"] for f in QgsVectorLayer(D + "국민대_건물.shp", "k", "ogr").getFeatures()}
    lay = QgsVectorLayer(D + "건물통합정보.shp", "b", "ogr")
    cubes, blds, clipped = [], [], 0
    for f in lay.getFeatures(roads.boundingBox()):
        g = f.geometry()
        if not g.intersects(roads) or g.area() < 15:
            continue
        if g.intersects(road_core):            # 도로를 덮는 건물(데이터 오류·필로티 등)은 도로 부분을 잘라낸다
            g = g.difference(road_core)
            clipped += 1
            if g.isEmpty() or g.area() < 15:
                continue
        try:
            h = float(f["A16"] or 0)
        except (TypeError, ValueError):
            h = 0.0
        if h <= 0:
            try:
                h = float(f["A26"] or 0) * FLOOR_H
            except (TypeError, ValueError):
                h = 0.0
        try:
            fl = float(f["A26"] or 0)
        except (TypeError, ValueError):
            fl = 0.0
        if fl > 0 and h > fl * 5.0:            # 높이 속성 오류(예: 3동 2호관 65.6 m) → 층수 기준
            h = fl * FLOOR_H
        h = h if h > 0 else DEFAULT_H
        name = f["A24"] or ""
        n0 = len(cubes)
        for part in (g.asGeometryCollection() if g.isMultipart() else [g]):
            for s in (S_MAX, 6.0, S_MIN):           # 좁은 건물은 작은 정육면체로
                s = min(s, h)
                inner = part.buffer(-s / 2, 4)
                if not inner.isEmpty() and inner.area() > 0.5:
                    break
            else:
                inner = QgsGeometry.fromPointXY(part.centroid().asPoint())
                s = min(S_MIN, h)
            nz = max(1, math.ceil(h / s))
            zs = [min(s / 2 + k * s, h - s / 2) for k in range(nz)]
            rings = []
            for ip in (inner.asGeometryCollection() if inner.isMultipart() else [inner]):
                if ip.type() == 0:              # 점
                    rings.append([ip.asPoint()])
                else:
                    rings.append(ip.asPolygon()[0])
            for ring in rings:
                line = QgsGeometry.fromPolylineXY(list(ring))
                L = line.length()
                step = 0.8 * s                      # 살짝 겹치게
                n = max(1, int(math.ceil(L / step)))
                for i in range(n):
                    d = L * i / n
                    p = line.interpolate(d).asPoint()
                    q = line.interpolate(min(d + 0.5, L)).asPoint() if L > 0 else p
                    mx, my = to_map(p.x(), p.y())
                    qx, qy = to_map(q.x(), q.y())
                    yaw = math.degrees(math.atan2(qy - my, qx - mx)) if (qx, qy) != (mx, my) else 0.0
                    for z in zs:
                        cubes.append([round(mx, 2), round(-my, 2), round(z, 2), round(-yaw, 1), round(s, 2), len(blds)])
        blds.append({"name": name, "kmu": f["A5"] in kmu, "h": h, "cubes": len(cubes) - n0})
    # 운동장(ground.shp: 축구장·농구장·테니스장) — CARLA 실행 중에는 바닥 색을 바꿀 수 없어 둘레에 철망 펜스를 친다
    props = []
    gpath = D + "ground.shp"
    if os.path.exists(gpath):
        from qgis.core import QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsProject
        gl = QgsVectorLayer(gpath, "g", "ogr")
        tr = QgsCoordinateTransform(gl.crs(), QgsCoordinateReferenceSystem("EPSG:5186"), QgsProject.instance())
        seg = FENCE_LEN * FENCE_SCALE
        for f in gl.getFeatures():
            g = QgsGeometry(f.geometry())
            g.transform(tr)
            for part in (g.asMultiPolygon() if g.isMultipart() else [g.asPolygon()]):
                line = QgsGeometry.fromPolylineXY(list(part[0]))
                L = line.length()
                for i in range(int(L // seg)):
                    p = line.interpolate(i * seg).asPoint()
                    q = line.interpolate(min((i + 1) * seg, L)).asPoint()
                    if road_core.contains(QgsGeometry.fromPointXY(p)):     # 도로 위에는 펜스 안 침
                        continue
                    mx, my = to_map(p.x(), p.y())
                    qx, qy = to_map(q.x(), q.y())
                    yaw = math.degrees(math.atan2(qy - my, qx - mx))
                    props.append([FENCE_MESH, round(mx, 2), round(-my, 2), 0.0, round(-yaw, 1), FENCE_SCALE])
    json.dump({"mesh": "/Engine/BasicShapes/Cube.Cube", "frame": "carla", "cubes": cubes, "buildings": blds,
               "props": props}, open(out, "w"), ensure_ascii=False)
    print(f"운동장 펜스 {len(props)} 개")
    nk = sum(b["kmu"] for b in blds)
    print(f"buildings {len(blds)} (국민대 {nk}), cubes {len(cubes)}, 도로와 겹쳐 잘린 건물 {clipped}")
    for b in sorted(blds, key=lambda b: -b["h"])[:8]:
        print(f"  {b['name'] or '-':20s} h {b['h']:5.1f} m  cubes {b['cubes']}")


if __name__ == "__main__":
    main()
