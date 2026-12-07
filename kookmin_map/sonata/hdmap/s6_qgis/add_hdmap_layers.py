"""6단계 검수용 QGIS 프로젝트: 기존 sonata/map/kookmin.qgs 에 HD map 산출물(COPC 점군, BEV GeoTIFF, 벡터 GPKG)을 그룹으로 추가해 새 .qgs 로 저장.
  QT_QPA_PLATFORM=offscreen python3 add_hdmap_layers.py OUT.qgs --copc map.copc.laz --tif bev_intensity.tif --gpkg vectors.gpkg [--name "HD map v2026-11-20"]
(호스트 python3 의 PyQGIS 사용.  검수: Topology Checker 플러그인, 정사영상과 겹쳐 vertex 편집)"""
import argparse, sys, os
from qgis.core import *
from qgis.PyQt.QtGui import QColor
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--base", default="/home/user/sv/sonata/map/kookmin.qgs")
ap.add_argument("--copc"); ap.add_argument("--tif", action="append", default=[]); ap.add_argument("--gpkg", action="append", default=[]); ap.add_argument("--name", default="HD map (auto)")
a = ap.parse_args()
app = QgsApplication([], False); app.initQgis()
p = QgsProject.instance(); p.read(a.base); root = p.layerTreeRoot(); grp = root.insertGroup(0, a.name)
style = {"lane_divider": ("255,255,0,255", 0.6), "road_boundary": ("255,120,0,255", 0.6), "stop_line": ("255,0,0,255", 0.8), "crosswalk": ("255,0,255,255", 0.5),
         "crosswalk_stripe": ("200,0,200,255", 0.3), "marking_other": ("0,200,0,255", 0.4), "drivable": ("0,150,255,255", 0.3),
         "left": ("0,255,255,255", 0.5), "right": ("0,255,255,255", 0.5), "left_orig": ("0,0,255,255", 0.3), "right_orig": ("0,0,255,255", 0.3)}
added = []
for gp in a.gpkg:
    from osgeo import ogr
    ds = ogr.Open(gp); names = [ds.GetLayerByIndex(i).GetName() for i in range(ds.GetLayerCount())]; ds = None
    for lname in names:
        l = QgsVectorLayer(f"{gp}|layername={lname}", f"{os.path.basename(gp).split('.')[0]}:{lname}", "ogr")
        if not l.isValid(): print("invalid", lname); continue
        col, w = style.get(lname, ("0,150,255,255", 0.4)); sym = l.renderer().symbol()
        if l.geometryType() == QgsWkbTypes.PolygonGeometry: sym.setColor(QColor(*[int(x) for x in col.split(",")])); sym.setOpacity(0.35)
        else: sym.setColor(QColor(*[int(x) for x in col.split(",")])); sym.setWidth(w)
        p.addMapLayer(l, False); grp.addLayer(l); added.append(lname)
for t in a.tif:
    l = QgsRasterLayer(t, t.split("/")[-1]); p.addMapLayer(l, False); n = grp.addLayer(l); n.setItemVisibilityChecked(False); added.append(l.name())
if a.copc:
    l = QgsPointCloudLayer(a.copc, "map COPC (EPSG:5186)", "copc")
    if l.isValid(): p.addMapLayer(l, False); n = grp.addLayer(l); n.setItemVisibilityChecked(False); added.append(l.name())
    else: print("COPC 레이어 생성 실패 (QGIS 버전이 point cloud 를 지원하는지 확인)")
print("write", p.write(a.out), added)
