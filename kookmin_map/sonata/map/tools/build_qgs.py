"""PyQGIS 로 kookmin.qgs 생성 (좌표계·초기 화면·스타일·라벨 포함) + 렌더 테스트 이미지."""
from qgis.core import *
from qgis.PyQt.QtCore import QSize
from qgis.PyQt.QtGui import QColor
import os, sys
OUT = "/home/user/sv/sonata/map/kookmin.qgs"
D = "/home/user/sv/sonata/map/kookmin/"
app = QgsApplication([], False); app.initQgis()
p = QgsProject.instance(); p.clear()
crs = QgsCoordinateReferenceSystem("EPSG:5186"); p.setCrs(crs)
def vec(name, file, epsg, fill, line, width=0.3, label=None, visible=True):
    l = QgsVectorLayer(D + file + ".shp", name, "ogr")
    l.setProviderEncoding("UTF-8"); l.setCrs(QgsCoordinateReferenceSystem(f"EPSG:{epsg}"))
    assert l.isValid(), name
    sym = QgsFillSymbol.createSimple({"color": fill, "outline_color": line, "outline_width": str(width),
                                      "style": "no" if fill.endswith(",0") else "solid"})
    l.setRenderer(QgsSingleSymbolRenderer(sym))
    if label:
        s = QgsPalLayerSettings(); s.fieldName = label
        tf = QgsTextFormat(); tf.setSize(8); b = QgsTextBufferSettings(); b.setEnabled(True); b.setSize(0.8); tf.setBuffer(b)
        s.setFormat(tf); s.scaleVisibility = True; s.maximumScale = 1; s.minimumScale = 6000
        l.setLabeling(QgsVectorLayerSimpleLabeling(s)); l.setLabelsEnabled(True)
    return l, visible
def xyz(name, url, visible):
    l = QgsRasterLayer(f"type=xyz&url={url}&zmax=19&zmin=0", name, "wms"); return l, visible
# 브이월드 개발키: 환경변수 VWORLD_KEY, 없으면 sonata/map/vworld_key.txt (둘 다 저장소에 커밋하지 않음)
VW_KEY = os.environ.get("VWORLD_KEY") or open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "vworld_key.txt")).read().strip()
layers = [  # 위에서 아래 순서
    vec("국민대_캠퍼스경계", "국민대_캠퍼스경계", 5186, "255,255,255,0", "220,0,0,255", 0.8),
    vec("국민대_건물", "국민대_건물", 5186, "255,140,0,60", "255,140,0,255", 0.4, "A24"),
    vec("실폭도로", "실폭도로", 5179, "255,255,255,0", "0,200,255,255", 0.4),
    vec("건물통합정보", "건물통합정보", 5186, "255,255,255,0", "255,220,0,255", 0.3, None, False),
    vec("연속지적도", "연속지적도", 5186, "255,255,255,0", "150,150,150,200", 0.2, None, False),
    (QgsRasterLayer("/home/user/sv/sonata/map/kookmin_ortho_5186.tif", "국민대 항공사진 0.25m (GeoTIFF)"), True),
    xyz("브이월드 항공사진 (온라인)",
        f"https://api.vworld.kr/req/wmts/1.0.0/{VW_KEY}/Satellite/{{z}}/{{y}}/{{x}}.jpeg", False),
    xyz("OpenStreetMap", "https://tile.openstreetmap.org/{z}/{x}/{y}.png", True),
]
root = p.layerTreeRoot()
for l, vis in layers:
    p.addMapLayer(l, False); node = root.addLayer(l); node.setItemVisibilityChecked(vis)
ext = QgsRectangle(198900, 556000, 200300, 557200)
p.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(ext, crs))
p.writeEntry("Paths", "/Absolute", False)
print("write", p.write(OUT))
ms = QgsMapSettings(); ms.setDestinationCrs(crs); ms.setExtent(ext); ms.setOutputSize(QSize(1000, 860))
ms.setBackgroundColor(QColor("white"))
ms.setLayers([l for l, v in layers if v and isinstance(l, QgsVectorLayer)])
j = QgsMapRendererSequentialJob(ms); j.start(); j.waitForFinished()
j.renderedImage().save(sys.argv[1])
q = QgsProject(); q.read(OUT); print("reread crs", q.crs().authid(), [x.name() for x in q.mapLayers().values() if not x.isValid()])
