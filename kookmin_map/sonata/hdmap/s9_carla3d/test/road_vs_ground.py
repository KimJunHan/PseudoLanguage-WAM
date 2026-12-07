"""경로 옆 실제 지면(교내 점군 낮은 점) vs CARLA 도로 z vs 지형 타일 z"""
import carla, numpy as np, json, sys
from scipy.spatial import cKDTree
c = carla.Client("localhost", 2100); c.set_timeout(60); m = c.get_world().get_map()
def read_pcd(f):
    b = open(f, "rb").read(); i = b.index(b"DATA binary\n") + len(b"DATA binary\n"); return np.frombuffer(b[i:], np.float32).reshape(-1, 4)[:, :3].astype(float)
P = read_pcd("/root/autoware_data/maps/Kookmin/pointcloud_map.pcd"); kt = cKDTree(P[:, :2])
T = np.array([t[:3] for t in json.load(open("/root/autoware_data/maps/Kookmin_carla_3d_v2/carla_props.json"))["terrain"]]); tt = cKDTree(T[:, :2])
for sx, sy in [(118, -70), (310, 9), (49, -6)]:
    wp = m.get_waypoint(carla.Location(sx, sy, 0), project_to_road=True)
    for k in range(0, 120, 30):
        w = wp.next(k + 0.1)[0]; tf = w.transform; r = tf.get_right_vector(); L = tf.location; row = []
        for off in (-10, -6, -4, 4, 6, 10):
            qx, qy = L.x + r.x * off, L.y + r.y * off
            idx = kt.query_ball_point([qx, -qy], 1.0); g = np.percentile(P[idx, 2], 10) if len(idx) > 5 else np.nan   # 지도 y = −CARLA y
            _, ti = tt.query([qx, qy]); row.append(f"{off:+d}: pcd {g - L.z:+5.1f} tile {T[ti, 2] - L.z:+5.1f}")
        print(f"site ({sx},{sy}) s{k:3d} road z {L.z:5.1f} | " + " | ".join(row))
