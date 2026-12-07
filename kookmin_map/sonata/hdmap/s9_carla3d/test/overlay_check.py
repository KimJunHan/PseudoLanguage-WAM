import carla, json, cv2, numpy as np
D = "/workspace/sv/sonata/hdmap/s9_carla3d/deco/"; g = json.load(open(D + "ortho_map.json")); im = cv2.imread(D + "ortho_map.png")
px = lambda x, y: (int((x - g["x0"]) / g["res"]), int((g["y1"] - y) / g["res"]))        # map frame
xodr = open("/root/autoware_data/maps/Kookmin_carla_3d_v2/carla_map.xodr").read(); m = carla.Map("k", xodr)
for w in m.generate_waypoints(2.0):
    l = w.transform.location; cv2.circle(im, px(l.x, -l.y), 2, (0, 255, 255), -1)
d = json.load(open("/root/autoware_data/maps/Kookmin_carla_3d_v2/carla_props.json"))
for c in d["cubes"]: cv2.circle(im, px(c[0], -c[1]), 4, (255, 0, 255), -1)
cv2.imwrite("/workspace/sv/logs/dense_preview/overlay.jpg", cv2.resize(im, None, fx=0.5, fy=0.5))
