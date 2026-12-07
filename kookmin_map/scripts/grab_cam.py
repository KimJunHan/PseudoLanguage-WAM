import sys, rclpy, numpy as np, cv2
from rclpy.node import Node
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
class G(Node):
    def __init__(s, topic, out):
        super().__init__("grab"); s.out = out; s.done = False
        s.create_subscription(Image, topic, s.cb, qos_profile_sensor_data)
    def cb(s, m):
        a = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
        if m.encoding.startswith("rgb"): a = a[..., ::-1]
        elif m.encoding.startswith("bgra"): a = a[..., :3]
        cv2.imwrite(s.out, a); s.done = True
rclpy.init(); n = G(sys.argv[1], sys.argv[2])
import time; t = time.time()
while rclpy.ok() and not n.done and time.time() - t < 20: rclpy.spin_once(n, timeout_sec=0.5)
print("saved" if n.done else "no image", sys.argv[2])
