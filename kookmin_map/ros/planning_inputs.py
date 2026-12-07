#!/usr/bin/env python3
"""perception:=false 로 띄운 Autoware 에서 planning 이 기다리는 perception 입력을 대신 발행한다.
  - /perception/obstacle_segmentation/pointcloud : /sensing/lidar/concatenated/pointcloud(base_link)에서
    지면(z < ground_z) 과 너무 높은 점(z > max_z)을 뺀 장애물 점군 (CARLA OpenDRIVE 월드는 평지라 높이 문턱으로 충분)
  - /perception/traffic_light_recognition/traffic_signals : 빈 배열 10 Hz (신호등 없음 → 교차로 통과)
  - /perception/occupancy_grid_map/map : base_link 기준 150 m x 150 m, 0.5 m 격자 전부 free(0) 10 Hz
    (behavior_path_planner 가 "waiting for occupancy_grid" 로 멈추지 않게)
  - /perception/object_recognition/objects : HiP-AD 출력(/hipad/objects_raw, 약 1 Hz)을 마지막 값으로 10 Hz 중계
    (perception/topic_rate_check/objects WARN 이면 autonomous 모드가 불가)
    python ros/planning_inputs.py --ros-args -p use_sim_time:=true [-p ground_z:=0.3 -p max_z:=3.0]
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import OccupancyGrid
from autoware_perception_msgs.msg import PredictedObjects
from autoware_internal_planning_msgs.msg import VelocityLimit
try:
    from autoware_perception_msgs.msg import TrafficLightGroupArray as TLArray
except ImportError:  # 구버전
    from autoware_perception_msgs.msg import TrafficSignalArray as TLArray


class PlanningInputs(Node):
    def __init__(self):
        super().__init__("planning_inputs")
        self.ground_z = self.declare_parameter("ground_z", 0.5).value   # 연석(wall_height 0.3) 윗면 점을 장애물에서 제외
        self.max_z = self.declare_parameter("max_z", 3.0).value
        self.n = 0
        self.pub_pc = self.create_publisher(PointCloud2, "/perception/obstacle_segmentation/pointcloud", qos_profile_sensor_data)
        self.create_subscription(PointCloud2, "/sensing/lidar/concatenated/pointcloud", self.on_pc, qos_profile_sensor_data)
        self.pub_tl = self.create_publisher(TLArray, "/perception/traffic_light_recognition/traffic_signals",
                                            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE))
        self.create_timer(0.1, self.on_tl)
        self.pub_og = self.create_publisher(OccupancyGrid, "/perception/occupancy_grid_map/map",
                                            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE))
        og = OccupancyGrid(); og.header.frame_id = "base_link"
        og.info.resolution = 0.5; og.info.width = 300; og.info.height = 300
        og.info.origin.position.x = -75.0; og.info.origin.position.y = -75.0; og.info.origin.orientation.w = 1.0
        og.data = [0] * (300 * 300); self.og = og
        self.create_timer(0.1, self.on_og)
        self.objs = PredictedObjects(); self.objs.header.frame_id = "map"
        self.create_subscription(PredictedObjects, "/hipad/objects_raw", self.on_obj, 1)
        self.pub_obj = self.create_publisher(PredictedObjects, "/perception/object_recognition/objects", 1)
        self.create_timer(0.1, self.on_obj_tick)
        self.relay_objects = bool(self.declare_parameter("relay_objects", True).value)
        self.max_vel = float(self.declare_parameter("max_vel", 0.0).value)   # >0 이면 전체 속도 상한 [m/s] 발행
        if self.max_vel > 0:
            self.pub_vl = self.create_publisher(VelocityLimit, "/planning/scenario_planning/max_velocity_default",
                                                QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            self.create_timer(1.0, self.on_vl)

    def on_vl(self):
        m = VelocityLimit(); m.stamp = self.get_clock().now().to_msg(); m.max_velocity = self.max_vel; m.use_constraints = False; self.pub_vl.publish(m)

    def on_obj(self, m):
        if self.relay_objects: self.objs = m   # False 면 빈 목록만 발행 (지도 검증 주행)

    def on_obj_tick(self):
        self.objs.header.stamp = self.get_clock().now().to_msg(); self.pub_obj.publish(self.objs)

    def on_og(self):
        self.og.header.stamp = self.get_clock().now().to_msg(); self.og.info.map_load_time = self.og.header.stamp
        self.pub_og.publish(self.og)

    def on_tl(self):
        m = TLArray(); m.stamp = self.get_clock().now().to_msg(); self.pub_tl.publish(m)

    def on_pc(self, msg):
        if msg.header.frame_id != "base_link":
            if self.n == 0: self.get_logger().warn(f"pointcloud frame {msg.header.frame_id} != base_link: 지면 필터 없이 중계")
            self.pub_pc.publish(msg); self.n += 1; return
        step = msg.point_step
        buf = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, step)
        off = {f.name: f.offset for f in msg.fields}
        z = buf[:, off["z"]:off["z"] + 4].copy().view(np.float32).ravel()
        keep = (z > self.ground_z) & (z < self.max_z) & np.isfinite(z)
        out = PointCloud2(header=msg.header, height=1, width=int(keep.sum()), fields=msg.fields, is_bigendian=msg.is_bigendian,
                          point_step=step, row_step=step * int(keep.sum()), data=buf[keep].tobytes(), is_dense=True)
        self.pub_pc.publish(out); self.n += 1
        if self.n % 100 == 1:
            self.get_logger().info(f"obstacle points {keep.sum()}/{len(z)} (ground_z={self.ground_z})")


def main():
    rclpy.init(); n = PlanningInputs()
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass


if __name__ == "__main__":
    main()
