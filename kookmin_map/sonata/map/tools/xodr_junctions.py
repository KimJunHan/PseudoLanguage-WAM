"""CARLA xodr(Osm2Odr 생성)의 교차로 연결 차로 중심선을 뽑아 Lanelet2 연결 lanelet 로 쓰게 JSON 으로 저장.
(lanelet 베지어 연결로와 CARLA 교차로 형상이 최대 3.4 m 어긋나 차량이 연석에 걸림 → CARLA 형상을 그대로 따른다)
    python3 xodr_junctions.py carla/kookmin.xodr lanelet2/junctions.json      (sv 컨테이너, carla 모듈)
출력: {"connections": [{"junction": "1000", "from": "r2", "to": "r1", "pts": [[x, y], ...]}]}  (map 좌표: CARLA y 반전)
"""
import json, sys, xml.etree.ElementTree as ET
import carla

xodr = open(sys.argv[1]).read()
root = ET.fromstring(xodr)
roads = {r.get("id"): r for r in root.findall("road")}
m = carla.Map("k", xodr)
out = []
for j in root.findall("junction"):
    for con in j.findall("connection"):
        cr = roads[con.get("connectingRoad")]
        link = cr.find("link"); pred = link.find("predecessor"); succ = link.find("successor")
        if pred is None or succ is None: continue
        lane_id = int(con.find("laneLink").get("to"))
        wp = m.get_waypoint_xodr(int(cr.get("id")), lane_id, 0.0 if lane_id < 0 else float(cr.get("length")))
        if wp is None: print("no waypoint", cr.get("name")); continue
        pts = [wp]
        while True:
            nxt = [w for w in pts[-1].next(1.0) if w.road_id == wp.road_id]
            if not nxt: break
            pts.append(nxt[0])
            if len(pts) > 400: break
        P = [[round(w.transform.location.x, 3), round(-w.transform.location.y, 3)] for w in pts]
        src = roads[pred.get("elementId")].get("name"); dst = roads[succ.get("elementId")].get("name")
        if lane_id > 0: src, dst = dst, src                      # 왼쪽 차로는 s 감소 방향으로 주행
        out.append(dict(junction=j.get("name"), id=int(j.get("id")), road=cr.get("name"), src=src, dst=dst, pts=P))
# 일반 도로의 차로 중심선도 저장: netconvert 가 2-도로 교차로를 합친 곳(xodr 에 교차로 없음)의 연결 lanelet 에 쓴다
lanes = []
for r in root.findall("road"):
    if r.get("junction") != "-1": continue
    for lane_id in (-1, 1):
        wp = m.get_waypoint_xodr(int(r.get("id")), lane_id, 0.0 if lane_id < 0 else float(r.get("length")))
        if wp is None: continue
        pts = [wp]
        while True:
            nxt = [w for w in pts[-1].next(1.0) if w.road_id == wp.road_id]
            if not nxt or len(pts) > 2000: break
            pts.append(nxt[0])
        lanes.append(dict(road=r.get("name"), lane=lane_id, pts=[[round(w.transform.location.x, 3), round(-w.transform.location.y, 3)] for w in pts]))
json.dump(dict(connections=out, lanes=lanes), open(sys.argv[2], "w"))
print(f"{len(lanes)} road lanes exported")
from collections import Counter
print(f"{len(out)} connections, junctions {sorted(Counter(c['junction'] for c in out).items())}")
for c in out[:6]:
    print(f"  {c['junction']} {c['src']}->{c['dst']} ({c['road']}) {len(c['pts'])} pts {c['pts'][0]} -> {c['pts'][-1]}")
