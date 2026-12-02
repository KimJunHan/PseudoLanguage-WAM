#!/usr/bin/env python
# 수정(2026-11-20, 사용자 지시 "평행주차·후진주차 모두"): 새 파일 — Town04 주차장(E2E-Parking, IV 2024 이 쓴 곳: x 264~304, y −241~−178)의 직각 슬롯으로
#   후진 주차하는 Bench2Drive 경로 XML. 주차장은 OpenDRIVE 도로가 아니므로 경로(leaderboard 는 도로 위 점만 받음)는 남쪽 도로(road 27→109→26, 동쪽
#   방향 차선 1, y≈−246.3)에서 출발해 주차장 입구(x≈285.6, E2E 자차 생성점 y −243.7 이 보도 띠 위 — 즉 도로와 주차장이 트여 있음) 앞에서 끝난다.
#   슬롯: E2E parking_position.py 의 2·3 열(x=290.9, 280.0; y −235.73…, 간격 ≈3.1 m). 2 열은 통로(x≈285.5)가 서쪽 → 최종 차 방향 yaw 180°, 3 열은 yaw 0°.
#   수정(2026-11-20, 2차 폐루프 뒤): 3 열 3 번 베이(280.0, −229.53)는 지도에 박힌 정차 차량이 차지해 경로 91006 은 XML 에서 4 번 베이(−226.43)로 바꿨다(직접 편집).
#   이웃: spawn_neighbors=2 → 좌우 이웃 2 대 + 맞은편 열 3 대(시나리오가 세움). 판정 허용 오차는 평행과 같음(0.6/0.4 m, 8°).
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from xml.dom import minidom

import carla

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
XODR = "/home1/irteam/data-vol1/carla/CARLA_0.9.15/CarlaUE4/Content/Carla/Maps/OpenDrive/Town04.xodr"
WEATHER = dict(cloudiness="80.0", fog_density="3.0", precipitation="0.0", precipitation_deposits="50.0",
               sun_altitude_angle="45.0", sun_azimuth_angle="0.0", wetness="0.0", wind_intensity="10.0", route_percentage="0")
ROW_X = {2: 290.9, 3: 280.0}
ROW_YAW = {2: 180.0, 3: 0.0}            # 최종 차 방향(통로를 바라봄)
BAY_Y = [-235.73, -232.73, -229.53, -226.43, -223.43, -220.23, -217.23, -214.03]   # 1~8 번 슬롯(E2E 목록)


def build(rows, bays, run_up, trigger_ahead, route_id0):
    m = carla.Map("Town04", open(XODR).read())
    end_wp = m.get_waypoint(carla.Location(x=285.6, y=-246.4, z=0.3), project_to_road=True, lane_type=carla.LaneType.Driving)
    assert end_wp.lane_id == 1 and abs(((end_wp.transform.rotation.yaw + 180) % 360) - 180) < 2.0, end_wp.transform   # 동쪽(yaw≈0) 차선
    def straightness(w):
        # 후보 도로를 8 m 더 거슬러 간 지점이 동쪽 직선 차선(y≈−246.2, yaw≈0)에 남아 있는 정도 — 교차로(x≈255~266) 합류에서 직진 연결 도로(109)를 고르기 위함
        far = w.previous(8.0)
        far = far[0] if far else w
        return abs(((far.transform.rotation.yaw + 180) % 360) - 180) / 10.0 + abs(far.transform.location.y + 246.2)

    def back(wp, dist):
        for _ in range(int(dist)):
            prev = wp.previous(1.0)
            wp = min(prev, key=straightness) if len(prev) > 1 else prev[0]
        return wp
    start_wp = back(end_wp, run_up)
    trig_wp = back(end_wp, trigger_ahead)
    assert abs(start_wp.transform.location.y + 246.2) < 1.0 and abs(trig_wp.transform.location.y + 246.2) < 1.0, (start_wp.transform, trig_wp.transform)
    routes = []
    rid = route_id0
    for row in rows:
        for b in bays:
            y = BAY_Y[b - 1]
            routes.append(dict(rid=rid, row=row, bay=b, slot=dict(x=ROW_X[row], y=y, z=0.0, yaw=ROW_YAW[row]),
                               start=start_wp.transform, trig=trig_wp.transform, end=end_wp.transform))
            rid += 1
    return routes


def to_xml(routes, out_path):
    root = ET.Element("routes")
    meta = []
    for r in routes:
        rt = ET.SubElement(root, "route", id=str(r["rid"]), town="Town04")
        wps = ET.SubElement(rt, "waypoints")
        for T in (r["start"], r["trig"], r["end"]):
            L = T.location
            ET.SubElement(wps, "position", x=f"{L.x:.1f}", y=f"{L.y:.1f}", z=f"{L.z:.1f}")
        sc = ET.SubElement(rt, "scenarios")
        s = ET.SubElement(sc, "scenario", name=f"ParkingEnter_{r['rid']}", type="ParkingEnter")
        T = r["trig"]
        ET.SubElement(s, "trigger_point", x=f"{T.location.x:.1f}", y=f"{T.location.y:.1f}", z=f"{T.location.z:.1f}", yaw=f"{T.rotation.yaw:.1f}")
        sl = r["slot"]
        ET.SubElement(s, "slot_x", value=f"{sl['x']:.2f}"); ET.SubElement(s, "slot_y", value=f"{sl['y']:.2f}")
        ET.SubElement(s, "slot_z", value=f"{sl['z']:.2f}"); ET.SubElement(s, "slot_yaw", value=f"{sl['yaw']:.2f}")
        ET.SubElement(s, "slot_length", value="5.00"); ET.SubElement(s, "slot_width", value="3.00")
        ET.SubElement(s, "slot_type", value="perpendicular"); ET.SubElement(s, "spawn_neighbors", value="2")
        ET.SubElement(s, "bay_pitch", value="3.10"); ET.SubElement(s, "aisle_width", value="6.00")
        ET.SubElement(s, "direction", value="right"); ET.SubElement(s, "difficulty", value=f"perp_row{r['row']}")
        ET.SubElement(s, "scenario_timeout", value="240.0")
        ws = ET.SubElement(rt, "weathers")
        for pct in ("0", "100"):
            w = dict(WEATHER); w["route_percentage"] = pct
            ET.SubElement(ws, "weather", **w)
        meta.append(dict(route_id=r["rid"], row=r["row"], bay=r["bay"], slot=r["slot"],
                         start=[round(r["start"].location.x, 2), round(r["start"].location.y, 2)], trigger=[round(r["trig"].location.x, 2), round(r["trig"].location.y, 2)],
                         end=[round(r["end"].location.x, 2), round(r["end"].location.y, 2)]))
    xml = minidom.parseString(ET.tostring(root)).toprettyxml(indent="   ")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    open(out_path, "w").write(xml)
    json.dump(meta, open(os.path.splitext(out_path)[0] + ".json", "w"), indent=1, ensure_ascii=False)
    print(f"wrote {out_path} ({len(routes)} routes) + .json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="2,3")
    ap.add_argument("--bays", default="1,2,3", help="E2E 번호(1=y −235.73, 2=−232.73, 3=−229.53 …)")
    ap.add_argument("--run-up", type=float, default=60.0)
    ap.add_argument("--trigger-ahead", type=float, default=25.0)
    ap.add_argument("--out", default=os.path.join(R, "bench2drive/leaderboard/data/parking_perpendicular_town04_20261120.xml"))
    a = ap.parse_args()
    routes = build([int(v) for v in a.rows.split(",")], [int(v) for v in a.bays.split(",")], a.run_up, a.trigger_ahead, 91001)
    to_xml(routes, a.out)
