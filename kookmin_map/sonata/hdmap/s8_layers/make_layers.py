"""교내+주차장 합친 지도(merge_campus_parking.py 결과) → 층별 지도 레이어.
  MAP/layers/campus.osm  교내 lanelet (기본 레이어, 항상 포함)
  MAP/layers/B3.osm      지하 3층(지금 지도, --floor B3): 통로·교차 연결·진입·진출 lanelet + parking_lot·parking_space   (B1.osm, B2.osm: 새 bag 처리 후)
  MAP/layers/layers.yaml 층 순서, 층마다 범위(parking_lot 다각형)·높이 범위, 파일
레이어 파일끼리 맞닿는 노드(예: r5 ↔ entry_0 이음점)는 같은 id 로 양쪽에 들어 있어, 합치면(id 합집합) 다시 이어진다.
ros/map_layer_manager.py 가 ego 위치·목표에 따라 필요한 레이어만 합쳐 /map/vector_map 으로 낸다.
  python3 make_layers.py MAP_DIR [--floor_prefix aisle,conn,entry,exit]
지금은 지하 1층만 있다: 다층 데이터가 오면 층별 parking 지도(층마다 make_parking_map.py)를 합칠 때 이름 앞에 B2_ 등을 붙여 구분한다."""
import argparse, os, yaml, numpy as np, xml.etree.ElementTree as ET
ap = argparse.ArgumentParser(); ap.add_argument("map"); ap.add_argument("--floor", default="B3", help="층 접두어가 없는 주차장 lanelet 의 층 (지금 지도는 지하 3층)"); a = ap.parse_args()
D = a.map.rstrip("/") + "/"; R = ET.parse(D + "lanelet2_map.osm").getroot()
tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
nodes = {n.get("id"): n for n in R.findall("node")}; ways = {w.get("id"): w for w in R.findall("way")}; rels = R.findall("relation")
def floor_of_name(nm):
    """lanelet 이름 → 층. 'B2_aisle..' 처럼 접두어가 있으면 그 층, 주차장 이름이면 B1, 나머지는 교내"""
    if not nm: return "campus"
    if nm[:3] in ("B1_", "B2_", "B3_"): return nm[:2]
    return a.floor if nm.startswith(("aisle", "conn", "entry", "exit")) else "campus"
layer_rel = {}; used_by = {}
for r in rels:
    L = floor_of_name(tag(r, "name")) if tag(r, "type") == "lanelet" else "campus"
    layer_rel.setdefault(L, []).append(r)
    for m in r.findall("member"):
        if m.get("type") == "way": used_by.setdefault(m.get("ref"), set()).add(L)
free_ways = {}
for wid, w in ways.items():
    if wid in used_by: continue
    t = tag(w, "type"); L = tag(w, "floor") or (a.floor if t in ("parking_lot", "parking_space") else "campus")
    free_ways.setdefault(L, []).append(w)
os.makedirs(D + "layers", exist_ok=True); info = {"base": "campus", "floors": [], "files": {}}
for L in sorted(set(layer_rel) | set(free_ways), key=lambda s: (s != "campus", s)):
    W = [ways[m.get("ref")] for r in layer_rel.get(L, []) for m in r.findall("member") if m.get("type") == "way"] + free_ways.get(L, [])
    W = list({w.get("id"): w for w in W}.values()); N = {nd.get("ref") for w in W for nd in w.findall("nd")}
    out = ET.Element("osm", version="0.6", generator="kookmin make_layers.py"); ET.SubElement(out, "MetaInfo", format_version="1", map_version="1")
    for nid in sorted(N, key=int): out.append(nodes[nid])
    for w in W: out.append(w)
    for r in layer_rel.get(L, []): out.append(r)
    ET.indent(out, "  "); ET.ElementTree(out).write(D + f"layers/{L}.osm", encoding="utf-8", xml_declaration=True)
    info["files"][L] = f"{L}.osm"
    print(f"{L}: lanelet {sum(1 for r in layer_rel.get(L, []) if tag(r, 'type') == 'lanelet')}, way {len(W)}, node {len(N)}")
    if L == "campus": continue
    # 층 범위: parking_lot 다각형, 높이: 그 층 parking_space·통로 노드 ele 범위(진입·진출 경사로는 지상까지 이어지므로 제외)
    lots = [[(float(tag(nodes[nd.get('ref')], 'local_x')), float(tag(nodes[nd.get('ref')], 'local_y'))) for nd in w.findall("nd")] for w in free_ways.get(L, []) if tag(w, "type") == "parking_lot"]
    zs = [float(tag(nodes[nd.get("ref")], "ele")) for r in layer_rel.get(L, []) if (tag(r, "name") or "").split("_")[-2 if (tag(r, "name") or "")[:3] in ("B1_", "B2_", "B3_") else 0].startswith(("aisle", "conn"))
          for m in r.findall("member") if m.get("type") == "way" for nd in ways[m.get("ref")].findall("nd")]
    zs = np.array(zs) if zs else np.zeros(1)
    flat = float(np.ptp(zs)) < 0.05 and abs(float(zs.mean())) < 0.05          # CARLA 평지 지도: 높이로 층 구분 불가
    info["floors"].append(dict(name=L, level=int(L[1]), footprint=[[round(x, 2), round(y, 2)] for x, y in (lots[0] if lots else [])],
                               z_min=None if flat else round(float(np.percentile(zs, 1)) - 1.5, 2), z_max=None if flat else round(float(np.percentile(zs, 99)) + 1.5, 2)))
for lv in (1, 2, 3):
    if not any(f["level"] == lv for f in info["floors"]): info.setdefault("pending", []).append(f"B{lv}")
info["floors"].sort(key=lambda f: f["level"])
yaml.safe_dump(info, open(D + "layers/layers.yaml", "w"), allow_unicode=True, sort_keys=False)
print("층:", [(f["name"], f["z_min"], f["z_max"]) for f in info["floors"]], "대기:", info.get("pending"))
