#!/usr/bin/env python3
"""CARLA 진짓값(ground-truth) 위치추정: 시뮬레이터 검증용 NDT 대체.
autoware_carla_interface 가 /sensing/gnss/pose_with_covariance 에 ego actor 의 map 자세(위치+방위)를 그대로 발행하므로,
이를 pose_estimator 출력(/localization/pose_estimator/pose_with_covariance)으로 중계해 EKF 가 융합하게 한다.
NDT 는 평지 OpenDRIVE 월드(연석 0.3 m·큐브 건물)에서 yaw 가 잘못 수렴하므로 LOC_GT=true 로 run_autoware.sh 를 띄우면
pose_source:=none 으로 NDT 를 빼고 이 노드가 pose 를 공급한다.
    python ros/gt_localizer.py --ros-args -p use_sim_time:=true
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseWithCovarianceStamped
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus


class GtLocalizer(Node):
    def __init__(self):
        super().__init__("gt_localizer")
        out = self.declare_parameter("topic_out", "/localization/pose_estimator/pose_with_covariance").value
        self.pub = self.create_publisher(PoseWithCovarianceStamped, out, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/sensing/gnss/pose_with_covariance", self.cb, 10)
        self.cov = [0.0] * 36
        for i, v in zip((0, 7, 14, 21, 28, 35), (1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5)):
            self.cov[i] = v
        self.n = 0
        # 진단 그래프(autoware-carla.yaml)가 ndt_scan_matcher: scan_matching_status 리프를 요구하므로 OK 로 대신 발행
        self.pub_diag = self.create_publisher(DiagnosticArray, "/diagnostics", 10)
        self.create_timer(0.1, self.on_diag)

    def on_diag(self):
        d = DiagnosticArray(); d.header.stamp = self.get_clock().now().to_msg()
        d.status.append(DiagnosticStatus(level=DiagnosticStatus.OK, name="ndt_scan_matcher: scan_matching_status",
                                         message="gt_localizer (CARLA ground truth)", hardware_id="gt_localizer"))
        self.pub_diag.publish(d)

    def cb(self, m):
        o = PoseWithCovarianceStamped(); o.header = m.header; o.header.frame_id = "map"
        o.pose.pose = m.pose.pose; o.pose.covariance = self.cov
        self.pub.publish(o); self.n += 1
        if self.n % 200 == 1:
            p = m.pose.pose.position
            self.get_logger().info(f"gt pose ({p.x:.2f}, {p.y:.2f}) #{self.n}")


def main():
    rclpy.init(); n = GtLocalizer()
    try: rclpy.spin(n)
    except KeyboardInterrupt: pass


if __name__ == "__main__":
    main()
