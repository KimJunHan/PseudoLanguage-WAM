"""Lanelet2 지도 검증: 로딩 오류, lanelet 길이·면적(경계 꼬임), 라우팅 그래프, 도로 간 경로.

sv 컨테이너(lanelet2 파이썬 바인딩)에서:
    python3 sonata/map/tools/check_lanelet2.py sonata/map/lanelet2
"""
import sys

import yaml
import lanelet2
from lanelet2.io import Origin
from lanelet2.projection import UtmProjector

d = sys.argv[1].rstrip("/") + "/"
o = yaml.safe_load(open(d + "map_projector_info.yaml"))["map_origin"]
m, err = lanelet2.io.loadRobust(d + "lanelet2_map.osm", UtmProjector(Origin(o["latitude"], o["longitude"])))
print("load errors:", len(err))
for e in err[:5]:
    print("  ", e)
ll = {l.attributes["name"]: l for l in m.laneletLayer}
bad = 0
for l in m.laneletLayer:
    p = [(q.x, q.y) for q in l.polygon2d()]
    a = 0.5 * abs(sum(p[i][0] * p[i - 1][1] - p[i - 1][0] * p[i][1] for i in range(len(p))))
    turn = l.attributes["turn_direction"] if "turn_direction" in l.attributes else "-"
    w = a / max(lanelet2.geometry.length2d(l), 1e-3)
    flag = "" if 2.5 < w < 5.0 else "  <-- 폭 이상"
    bad += bool(flag)
    print(f"  {l.attributes['name']:16s} 길이 {lanelet2.geometry.length2d(l):5.1f} m  평균폭 {w:4.2f} m  {turn}{flag}")
tr = lanelet2.traffic_rules.create(lanelet2.traffic_rules.Locations.Germany, lanelet2.traffic_rules.Participants.Vehicle)
g = lanelet2.routing.RoutingGraph(m, tr)
print("routing graph errors:", list(g.checkValidity()))
names = sorted({n.rsplit("_", 1)[0] for n in ll if n.endswith("_fwd")})
ok, tot = 0, 0
for a in names:
    for b in names:
        if a == b:
            continue
        tot += 1
        best = None
        for sa in ("_fwd", "_bwd"):          # 어느 방향으로든 a 에서 출발해 b 에 도달하면 연결
            for sb in ("_fwd", "_bwd"):
                r = g.getRoute(ll[a + sa], ll[b + sb])
                sp = r.shortestPath() if r else None
                if sp and (best is None or len(sp) < len(best)):
                    best = sp
        ok += bool(best)
        print(f"  {a:10s} -> {b:10s}", "OK  " + " > ".join(x.attributes["name"] for x in best) if best else "연결 없음")
print(f"summary: lanelets {len(ll)}, 폭 이상 {bad}, 경로 {ok}/{tot}")
