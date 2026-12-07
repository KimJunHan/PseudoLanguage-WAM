"""국민대 작업 경계(초안): 국민대 건물 + 캠퍼스 도로(Lanelet2 중심선)를 감싸는 폴리곤.

지적 경계(연속지적도)는 건물·항공사진과 수 m 씩 어긋나므로 쓰지 않는다.
건물 버퍼 ∪ 도로 버퍼 → 닫힘 연산(+CLOSE/-CLOSE)으로 틈 메우기 → 구멍 제거 → 단순화.
결과는 QGIS(항공사진 위)에서 Vertex Tool 로 다듬는 것을 전제로 한 초안이다.

    QT_QPA_PLATFORM=offscreen python3 make_work_boundary.py [preview.png]
"""
import os
import sys

from qgis.core import (QgsApplication, QgsCoordinateReferenceSystem, QgsFeature, QgsField, QgsFields, QgsGeometry,
                       QgsPointXY, QgsVectorFileWriter, QgsVectorLayer, QgsWkbTypes, QgsCoordinateTransformContext)
from qgis.PyQt.QtCore import QVariant

sys.path.insert(0, os.path.dirname(__file__))
from make_lanelet2 import ROADS, X_OFF, Y_OFF  # noqa: E402  도로 중심선(항공사진에서 딴 것)

D = "/home/user/sv/sonata/map/kookmin/"
OUT = D + "국민대_작업경계.shp"
B_BUF, R_BUF, CLOSE, SIMPLIFY = 10.0, 9.0, 45.0, 1.5   # 건물·도로 여유폭, 틈 메우기 반경, 단순화 허용오차 [m]

app = QgsApplication([], False)
app.initQgis()
bld = QgsVectorLayer(D + "국민대_건물.shp", "b", "ogr")
geoms = [f.geometry().buffer(B_BUF, 8) for f in bld.getFeatures()]
for pts in ROADS.values():
    line = QgsGeometry.fromPolylineXY([QgsPointXY(x + X_OFF, y + Y_OFF) for x, y in pts])
    geoms.append(line.buffer(R_BUF, 8))
u = QgsGeometry.unaryUnion(geoms).buffer(CLOSE, 8).buffer(-CLOSE, 8)
parts = []
for g in u.asGeometryCollection() if u.isMultipart() else [u]:
    poly = g.asPolygon()
    parts.append(QgsGeometry.fromPolygonXY([poly[0]]).simplify(SIMPLIFY))   # 바깥 고리만 → 구멍 제거
parts = sorted([g for g in parts if g.area() >= 1500.0], key=lambda g: -g.area())   # 1500 m2 미만 외딴 조각은 제외
fields = QgsFields()
fields.append(QgsField("name", QVariant.String))
fields.append(QgsField("area_m2", QVariant.Double))
opt = QgsVectorFileWriter.SaveVectorOptions()
opt.driverName, opt.fileEncoding = "ESRI Shapefile", "UTF-8"
w = QgsVectorFileWriter.create(OUT, fields, QgsWkbTypes.Polygon, QgsCoordinateReferenceSystem("EPSG:5186"),
                               QgsCoordinateTransformContext(), opt)
for i, g in enumerate(parts):
    f = QgsFeature(fields)
    f.setGeometry(g)
    f.setAttributes(["국민대 작업경계" if i == 0 else f"국민대 작업경계 (떨어진 구역 {i})", round(g.area(), 1)])
    w.addFeature(f)
del w
for i, g in enumerate(parts):
    bb = g.boundingBox()
    print(f"part {i}: area {g.area():,.0f} m2, {bb.width():.0f} x {bb.height():.0f} m, vertices {len(g.asPolygon()[0])}")

if len(sys.argv) > 1:   # 항공사진 위 미리보기
    import subprocess
    from PIL import Image, ImageDraw
    bb = parts[0].boundingBox()
    x0, y0, x1, y1, r = bb.xMinimum() - 60, bb.yMinimum() - 60, bb.xMaximum() + 60, bb.yMaximum() + 60, 0.5
    tmp = sys.argv[1] + ".base.png"
    subprocess.run(["gdal_translate", "-q", "-projwin", str(x0), str(y1), str(x1), str(y0), "-tr", str(r), str(r),
                    "-of", "PNG", "/home/user/sv/sonata/map/kookmin_ortho_5186.tif", tmp], check=True)
    im = Image.open(tmp).convert("RGB")
    d = ImageDraw.Draw(im)
    P = lambda p: ((p.x() - x0) / r, (y1 - p.y()) / r)
    for f in bld.getFeatures():
        for ring in f.geometry().asMultiPolygon() if f.geometry().isMultipart() else [f.geometry().asPolygon()]:
            d.line([P(q) for q in ring[0]], fill=(255, 150, 0), width=2)
    for g in parts:
        d.line([P(q) for q in g.asPolygon()[0]], fill=(0, 255, 120), width=4)
    im.save(sys.argv[1])
    for t in (tmp, tmp + ".aux.xml"):
        if os.path.exists(t):
            os.remove(t)
