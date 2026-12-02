#!/usr/bin/env python
# 수정(2026-11-20): 새 파일 — CARLA 서버 없이(OpenDrive 파일로 carla.Map 생성) Bench2Drive 형식의 "자차 평행 주차" 경로 XML 을 만든다.
#   방법: 교차로가 아닌 직선 주행 차선 중 오른쪽에 주차 차선이 있는 구간을 찾고, leaderboard 가 그 마을에서 정적 주차차를 세우는 슬롯 목록
#   (leaderboard/utils/parked_vehicles.py; 간격 5.64 m)에서 **빈 슬롯**(목록에 없는 자리)을 찾아 목표 슬롯으로 삼는다.
#   - easy: 빈 슬롯 2 개 연속(이웃 차 사이 자유 길이 ≈ 2×5.64 − 차 길이 ≈ 6.4+5.64 m), hard: 빈 슬롯 1 개(자유 길이 ≈ 6.4 m).
#   - 경로: 슬롯보다 run_up(기본 130 m) 앞의 같은 차선에서 출발 → 슬롯 5 m 앞(주행 차선 위)에서 끝. 트리거 지점 = 슬롯 60 m 앞.
#   - 시나리오 요소 ParkingEnter(srunner/scenarios/parking_enter.py): slot_x/y/z/yaw(CARLA 좌표·도), slot_length, slot_width, direction, difficulty.
#   출력: --out XML, 그리고 같은 이름 .json(선택 근거). 날씨는 Bench2Drive dev10 과 같은 기본값 1 종.
import argparse
import collections
import json
import math
import os
import sys
import xml.etree.ElementTree as ET
from xml.dom import minidom

import carla

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(R, "bench2drive", "leaderboard"))
from leaderboard.utils import parked_vehicles as PV   # noqa: E402

PITCH = 5.64                 # 정적 슬롯 간격(Town12/13 목록에서 관측)
PARKED_LEN = 4.9 * 0.9       # 정적 주차차 메시는 scale 0.9
WEATHER = dict(cloudiness="80.0", fog_density="3.0", precipitation="0.0", precipitation_deposits="50.0",
               sun_altitude_angle="45.0", sun_azimuth_angle="-1.0", wetness="20.0", wind_intensity="10.0")


def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def load_map(town):
    xodr = os.path.join(os.environ.get("CARLA_ROOT", "/home1/irteam/data-vol1/carla/CARLA_0.9.15"),
                        "CarlaUE4/Content/Carla/Maps", town, "OpenDrive", f"{town}.xodr")
    if not os.path.isfile(xodr):
        xodr = os.path.join(os.environ.get("CARLA_ROOT", "/home1/irteam/data-vol1/carla/CARLA_0.9.15"),
                            "CarlaUE4/Content/Carla/Maps/OpenDrive", f"{town}.xodr")
    return carla.Map(town, open(xodr).read())


def straight_segments(m, min_len, step=2.0):
    """오른쪽에 주차 차선이 있는 직선 주행 차선 구간: (key) -> 정렬된 waypoint 목록."""
    wps = m.generate_waypoints(step)
    groups = collections.defaultdict(list)
    for w in wps:
        if w.is_junction:
            continue
        r = w.get_right_lane()
        if r is None or r.lane_type != carla.LaneType.Parking:
            continue
        groups[(w.road_id, w.section_id, w.lane_id)].append(w)
    segs = []
    for k, ws in groups.items():
        ws.sort(key=lambda w: w.s if w.lane_id < 0 else -w.s)
        if abs(ws[-1].s - ws[0].s) < min_len:
            continue
        yaws = [w.transform.rotation.yaw for w in ws]
        if ang_diff(yaws[-1], yaws[0]) > 4 or max(ang_diff(a, b) for a, b in zip(yaws[1:], yaws[:-1])) > 2:
            continue
        segs.append((k, ws))
    return segs


def along(ws, wp0, dist):
    """ws 안에서 wp0 로부터 진행 방향으로 dist(음수 = 뒤) 떨어진 waypoint(가장 가까운 것)."""
    s0 = wp0.s
    sgn = 1 if wp0.lane_id < 0 else -1          # lane_id<0 이면 s 증가 방향으로 진행
    target_s = s0 + sgn * dist
    return min(ws, key=lambda w: abs(w.s - target_s))


def empty_slots_on_segment(ws, town_slots, max_lat=0.6):
    """구간의 오른쪽 주차 차선 위 정적 슬롯들을 종 방향으로 정렬하고, 간격이 PITCH 의 2·3 배인 곳(빈 슬롯 1·2 개)을 찾는다."""
    p_mid = ws[len(ws) // 2].get_right_lane().transform
    fwd = p_mid.get_forward_vector()
    f = (fwd.x, fwd.y)
    pc = (p_mid.location.x, p_mid.location.y)
    # 구간 길이 범위 안의 정적 슬롯 중 주차 차선 중심선에서 횡 max_lat 이내
    seg_len = abs(ws[-1].s - ws[0].s)
    hits = []
    for sl in town_slots:
        dx, dy = sl["location"][0] - pc[0], sl["location"][1] - pc[1]
        lon = dx * f[0] + dy * f[1]
        lat = -dx * f[1] + dy * f[0]
        if abs(lon) <= seg_len / 2 + PITCH and abs(lat) <= max_lat:
            hits.append((lon, sl))
    hits.sort(key=lambda t: t[0])
    out = []
    for (l0, a), (l1, b) in zip(hits[:-1], hits[1:]):
        gap = l1 - l0
        n_empty = round(gap / PITCH) - 1
        if n_empty in (1, 2) and abs(gap - (n_empty + 1) * PITCH) < 0.4:
            center_lon = (l0 + l1) / 2
            free_len = gap - PARKED_LEN
            x = pc[0] + f[0] * center_lon
            y = pc[1] + f[1] * center_lon
            out.append(dict(n_empty=n_empty, lon=center_lon, free_len=round(free_len, 2), x=round(x, 2), y=round(y, 2),
                            z=round((a["location"][2] + b["location"][2]) / 2, 2), yaw=round(p_mid.rotation.yaw, 2),
                            neighbors=[a["mesh"].split("/")[-1], b["mesh"].split("/")[-1]]))
    return out, pc, f


def build(town, n_easy, n_hard, run_up, trigger_ahead, seed, route_id0):
    m = load_map(town)
    town_slots = getattr(PV, town, [])
    if not town_slots:
        sys.exit(f"{town}: parked_vehicles 목록 없음")
    segs = straight_segments(m, min_len=run_up + 40)
    cands = []
    for k, ws in segs:
        empties, pc, f = empty_slots_on_segment(ws, town_slots)
        for e in empties:
            # 슬롯 중심을 주행 차선 위로 투영한 waypoint 와, 그보다 run_up 뒤의 출발점·trigger 지점이 모두 구간 안에 있어야 한다
            slot_loc = carla.Location(e["x"], e["y"], e["z"])
            wp_slot = min(ws, key=lambda w: w.transform.location.distance(slot_loc))
            if wp_slot.transform.location.distance(slot_loc) > 3.5:
                continue
            start = along(ws, wp_slot, -run_up)
            if abs(start.s - wp_slot.s) < run_up - 6:
                continue
            trig = along(ws, wp_slot, -trigger_ahead)
            end = along(ws, wp_slot, -5.0)
            cands.append(dict(town=town, road=k[0], lane=k[2], **e, start=start, trig=trig, end=end, wp_slot=wp_slot))
    import random
    rnd = random.Random(seed)
    rnd.shuffle(cands)
    easy = [c for c in cands if c["n_empty"] == 2][:n_easy]
    hard = [c for c in cands if c["n_empty"] == 1][:n_hard]
    print(f"{town}: 직선 구간 {len(segs)}, 빈 슬롯 후보 {len(cands)} (2칸 {sum(c['n_empty']==2 for c in cands)}, 1칸 {sum(c['n_empty']==1 for c in cands)})")
    routes = []
    rid = route_id0
    for diff, lst in (("easy", easy), ("hard", hard)):
        for c in lst:
            routes.append((rid, diff, c)); rid += 1
    return routes


def to_xml(routes, out_path):
    root = ET.Element("routes")
    meta = []
    for rid, diff, c in routes:
        r = ET.SubElement(root, "route", id=str(rid), town=c["town"])
        wps = ET.SubElement(r, "waypoints")
        for w in (c["start"], c["trig"], c["end"]):
            L = w.transform.location
            ET.SubElement(wps, "position", x=f"{L.x:.1f}", y=f"{L.y:.1f}", z=f"{L.z:.1f}")
        sc = ET.SubElement(r, "scenarios")
        s = ET.SubElement(sc, "scenario", name=f"ParkingEnter_{rid}", type="ParkingEnter")
        T = c["trig"].transform
        ET.SubElement(s, "trigger_point", x=f"{T.location.x:.1f}", y=f"{T.location.y:.1f}", z=f"{T.location.z:.1f}", yaw=f"{T.rotation.yaw:.1f}")
        ET.SubElement(s, "slot_x", value=f"{c['x']:.2f}"); ET.SubElement(s, "slot_y", value=f"{c['y']:.2f}")
        ET.SubElement(s, "slot_z", value=f"{c['z']:.2f}"); ET.SubElement(s, "slot_yaw", value=f"{c['yaw']:.2f}")
        ET.SubElement(s, "slot_length", value=f"{c['free_len']:.2f}"); ET.SubElement(s, "slot_width", value="2.50")
        ET.SubElement(s, "direction", value="right"); ET.SubElement(s, "difficulty", value=diff)
        ws = ET.SubElement(r, "weathers")
        for pct in ("0", "100"):
            ET.SubElement(ws, "weather", route_percentage=pct, **WEATHER)
        meta.append(dict(route_id=rid, difficulty=diff, town=c["town"], road=c["road"], lane=c["lane"], slot=dict(x=c["x"], y=c["y"], z=c["z"], yaw=c["yaw"]),
                         free_len=c["free_len"], n_empty=c["n_empty"], neighbors=c["neighbors"],
                         start=[round(v, 2) for v in (c["start"].transform.location.x, c["start"].transform.location.y, c["start"].transform.location.z)],
                         trigger=[round(v, 2) for v in (c["trig"].transform.location.x, c["trig"].transform.location.y)],
                         end=[round(v, 2) for v in (c["end"].transform.location.x, c["end"].transform.location.y)]))
    xml = minidom.parseString(ET.tostring(root)).toprettyxml(indent="   ")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    open(out_path, "w").write(xml)
    json.dump(meta, open(os.path.splitext(out_path)[0] + ".json", "w"), indent=1, ensure_ascii=False)
    print(f"wrote {out_path} ({len(routes)} routes) + .json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--towns", default="Town12,Town13")
    ap.add_argument("--n-easy", type=int, default=4, help="마을당 빈 슬롯 2칸 경로 수")
    ap.add_argument("--n-hard", type=int, default=2, help="마을당 빈 슬롯 1칸 경로 수")
    ap.add_argument("--run-up", type=float, default=130.0)
    ap.add_argument("--trigger-ahead", type=float, default=60.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(R, "bench2drive/leaderboard/data/parking_parallel_20261120.xml"))
    a = ap.parse_args()
    routes = []
    rid = 90001
    for t in a.towns.split(","):
        rs = build(t.strip(), a.n_easy, a.n_hard, a.run_up, a.trigger_ahead, a.seed, rid)
        routes += rs; rid += 100
    to_xml(routes, a.out)
