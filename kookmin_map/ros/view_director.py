#!/usr/bin/env python3
"""교내 ↔ 지하주차장 전환 때 화면을 바꾸는 노드 (rviz + CARLA spectator).
ego 위치(/localization/kinematic_state)가 지도의 parking_lot 다각형 안이면 'garage', 밖이면 'campus' (경계 히스테리시스).
  rviz : /sv/rviz_view (geometry_msgs/Vector3 x=거리, y=피치, z=요) → sv_rviz_view/DirectedFollower 뷰가 부드럽게 이동
         /sv/area_marker : ego 위 구역 이름 글자
  CARLA: spectator — 교내는 뒤에서 따라가는 추적 카메라, 주차장은 더 높이·비스듬히 내려다보는 카메라 (전환은 ~1.5 s 보간)
         CARLA 창에서 사용자가 시점을 움직이면(마우스 오른쪽 드래그 + WASD 등) 그때부터 manual_hold 초(기본 20) 동안
         따라가기를 멈춘다. 움직임이 멈추고 그 시간이 지나거나, 교내↔주차장 전환이 일어나면 다시 따라간다.
         carla_follow:=false 면 spectator 를 아예 건드리지 않음.
  python ros/view_director.py --ros-args -p use_sim_time:=true -p map_path:=/root/autoware_data/maps/X -p carla_port:=2100
parking_lot 이 없는 지도에서는 계속 campus 뷰(ego 추종)만 한다."""
import math, os, threading, time, xml.etree.ElementTree as ET
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Vector3
from visualization_msgs.msg import Marker
from std_msgs.msg import String
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

VIEWS = {  # rviz (거리 m, 피치 rad, 요 rad)   CARLA (뒤 m, 높이 m, 피치 deg) — 주차장은 천장(Kookmin_carla_3d) 밑이라 낮게 따라감
    "campus": dict(rviz=(40.0, 0.55, math.pi), carla=(10.0, 5.0, -18.0), label="교내 · CAMPUS", color=(0.30, 0.65, 1.0)),
    "garage": dict(rviz=(24.0, 1.20, math.pi), carla=(7.0, 2.2, -8.0), label="지하주차장 · PARKING", color=(1.0, 0.62, 0.15)),
}


def load_parking_lots(osm):
    """parking_lot 닫힌 way → 지도(local) 좌표 다각형. 주차장 지도 노드는 local_x/local_y 태그를 가진다."""
    r = ET.parse(osm).getroot(); tag = lambda e, k: next((t.get("v") for t in e.findall("tag") if t.get("k") == k), None)
    N = {n.get("id"): n for n in r.findall("node")}; polys = []
    for w in r.findall("way"):
        if tag(w, "type") != "parking_lot": continue
        pts = []
        for nd in w.findall("nd"):
            n = N[nd.get("ref")]; lx, ly = tag(n, "local_x"), tag(n, "local_y")
            if lx is None:
                from lanelet2.projection import UtmProjector; from lanelet2.io import Origin; import lanelet2, yaml, os
                o = yaml.safe_load(open(os.path.join(os.path.dirname(osm), "map_projector_info.yaml")))["map_origin"]
                p = UtmProjector(Origin(o["latitude"], o["longitude"])).forward(lanelet2.core.GPSPoint(float(n.get("lat")), float(n.get("lon")), 0))
                lx, ly = p.x, p.y
            pts.append((float(lx), float(ly)))
        if len(pts) >= 4: polys.append(Polygon(pts).buffer(0))
    return unary_union(polys) if polys else None


class ViewDirector(Node):
    def __init__(self):
        super().__init__("view_director")
        mp = self.declare_parameter("map_path", "").value
        self.port = int(self.declare_parameter("carla_port", 0).value); self.host = self.declare_parameter("carla_host", "localhost").value
        if not self.declare_parameter("carla_follow", True).value: self.port = 0
        self.manual_hold = float(self.declare_parameter("manual_hold", 20.0).value); self.switched = False
        self.lot = load_parking_lots(mp.rstrip("/") + "/lanelet2_map.osm") if mp else None
        self.inner = self.lot.buffer(0.5) if self.lot is not None else None; self.outer = self.lot.buffer(3.0) if self.lot is not None else None
        self.mode, self.pos = None, None
        q = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub_view = self.create_publisher(Vector3, "/sv/rviz_view", q)
        self.pub_mark = self.create_publisher(Marker, "/sv/area_marker", 1)
        self.create_subscription(Odometry, "/localization/kinematic_state", self.odom, 1)
        self.floor = ""   # map_layer_manager 가 알려주는 층 (B1 ...)
        self.create_subscription(String, "/sv/ego_layer", lambda m_: setattr(self, "floor", "" if m_.data == "campus" else m_.data), q)
        self.create_timer(0.5, self.marker)
        self.get_logger().info(f"parking_lot {'%.0f m²' % self.lot.area if self.lot is not None else '없음'}, CARLA spectator {'port %d' % self.port if self.port else 'off'}")
        self.set_mode("campus")
        if self.port: threading.Thread(target=self.carla_loop, daemon=True).start()

    def set_mode(self, m):
        if m == self.mode: return
        self.mode = m; self.switched = True; d, p, y = VIEWS[m]["rviz"]; self.pub_view.publish(Vector3(x=d, y=p, z=y))
        self.get_logger().info(f"화면 전환 → {m} ({VIEWS[m]['label']})" + (f" at ({self.pos[0]:.1f},{self.pos[1]:.1f})" if self.pos else ""))

    def odom(self, msg):
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y; self.pos = (x, y)
        if self.lot is None: return
        P = Point(x, y)
        if self.mode != "garage" and self.inner.contains(P): self.set_mode("garage")
        elif self.mode == "garage" and not self.outer.contains(P): self.set_mode("campus")

    def marker(self):
        if self.pos is None: return
        v = VIEWS[self.mode]; m = Marker(); m.header.frame_id = "map"; m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = "sv_area", 0, Marker.TEXT_VIEW_FACING, Marker.ADD
        m.pose.position.x, m.pose.position.y = self.pos; m.pose.position.z = 7.0; m.pose.orientation.w = 1.0
        m.scale.z = 2.2; m.color.r, m.color.g, m.color.b = v["color"]; m.color.a = 1.0
        m.text = v["label"].replace("지하주차장", f"지하주차장 {self.floor}") if self.mode == "garage" and self.floor else v["label"]
        self.pub_mark.publish(m)

    def carla_loop(self):
        import carla
        ego = spec = w = None; cur = None; last_set = None; manual_until = 0.0
        while rclpy.ok():
            try:
                if w is None:
                    c = carla.Client(self.host, self.port); c.set_timeout(10.0); w = c.get_world(); spec = w.get_spectator(); last_set = None
                w.wait_for_tick(5.0)
                if ego is None:
                    vs = [v for v in w.get_actors().filter("vehicle.*") if v.attributes.get("role_name") in ("ego_vehicle", "hero")]
                    if not vs: time.sleep(1.0); continue
                    ego = vs[0]; self.get_logger().info(f"CARLA spectator → ego {ego.type_id}")
                if os.path.exists("/tmp/sv_freecam"):         # scripts/carla_freecam.py 자유 시점 중: 손대지 않음
                    last_set = None; cur = None; continue
                now = time.time(); st = spec.get_transform()
                if last_set is not None:                    # 우리가 둔 자리에서 움직였으면 = 사용자가 조작 중
                    moved = st.location.distance(last_set.location) > 0.3 or abs((st.rotation.yaw - last_set.rotation.yaw + 180) % 360 - 180) > 1.0 \
                        or abs(st.rotation.pitch - last_set.rotation.pitch) > 1.0
                    if moved:
                        if now >= manual_until: self.get_logger().info(f"CARLA 시점 수동 조작 → {self.manual_hold:.0f} s 동안 따라가기 멈춤")
                        manual_until = now + self.manual_hold; last_set = st
                if self.switched: manual_until = 0.0; self.switched = False   # 구역 전환 땐 다시 따라감
                if now < manual_until:
                    last_set = st; cur = None; continue
                t = ego.get_transform(); back, h, pitch = VIEWS[self.mode]["carla"]; yaw = math.radians(t.rotation.yaw)
                goal = [t.location.x - back * math.cos(yaw), t.location.y - back * math.sin(yaw), t.location.z + h, pitch, t.rotation.yaw]
                if cur is None: cur = [st.location.x, st.location.y, st.location.z, st.rotation.pitch, st.rotation.yaw]
                k = 0.06                                     # 20 Hz tick 에서 ~1.5 s 에 수렴
                dyaw = (goal[4] - cur[4] + 180) % 360 - 180
                near = abs(goal[3] - cur[3]) < 1 and math.dist(goal[:3], cur[:3]) < 2.0
                cur = [cur[i] + (goal[i] - cur[i]) * (0.5 if near else k) for i in range(4)] + [cur[4] + dyaw * (0.3 if near else k)]
                last_set = carla.Transform(carla.Location(*cur[:3]), carla.Rotation(pitch=cur[3], yaw=cur[4]))
                spec.set_transform(last_set)
            except RuntimeError as e:                        # 서버·월드 재시작 시 재연결
                self.get_logger().warn(f"CARLA 재연결: {e}"); w = ego = None; time.sleep(2.0)


def main():
    rclpy.init(); n = ViewDirector()
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass


if __name__ == "__main__":
    main()
