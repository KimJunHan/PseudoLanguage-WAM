import carla, json, math, time, sys, numpy as np, cv2
d = json.load(open("/root/autoware_data/maps/Kookmin_carla_3d_v2/carla_props.json"))
glass = [p for p in d["planes"] if p[7] == 46]; print("glass planes", len(glass), glass[:2])
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world(); bl = w.get_blueprint_library()
names = w.get_names_of_all_objects(); print("objects", len(names))
x, y, z, p, yw, r, s, ci = glass[len(glass) // 2]
th = math.radians(yw + 180); n = (math.cos(th), math.sin(th))       # 바깥 법선 (판 yaw = 법선 + 180)
cam_bp = bl.find("sensor.camera.rgb"); cam_bp.set_attribute("image_size_x", "1280"); cam_bp.set_attribute("image_size_y", "720")
cam = w.spawn_actor(cam_bp, carla.Transform(carla.Location(x + n[0] * 14, y + n[1] * 14, z + 1), carla.Rotation(yaw=math.degrees(th) + 180, pitch=-3)))
img = []; cam.listen(lambda im: img.append(im)); time.sleep(3.0)
cv2.imwrite(sys.argv[1], np.frombuffer(img[-1].raw_data, np.uint8).reshape(720, 1280, 4)[:, :, :3]); cam.stop()
