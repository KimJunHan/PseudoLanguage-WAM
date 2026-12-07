"""외관 확인용 시점 몇 개 촬영: 운전자 시점(평가 경로 3곳) + 상공 비스듬히 2곳"""
import carla, time, sys, os, numpy as np, cv2
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world(); bl = w.get_blueprint_library(); m = w.get_map()
w.set_weather(carla.WeatherParameters.ClearNoon)
cam_bp = bl.find("sensor.camera.rgb"); cam_bp.set_attribute("image_size_x", "1280"); cam_bp.set_attribute("image_size_y", "720"); cam_bp.set_attribute("fov", "90")
V = []
for i, (sx, sy, k) in enumerate([(118, -70, 30), (310, 9, 20), (49, -6, 40)]):
    t = m.get_waypoint(carla.Location(sx, sy, 0), project_to_road=True).next(k)[0].transform
    f = t.get_forward_vector(); V.append((f"drive{i}", carla.Transform(carla.Location(t.location.x - f.x * 4, t.location.y - f.y * 4, t.location.z + 1.8), carla.Rotation(pitch=-5, yaw=t.rotation.yaw))))
V += [("aerial0", carla.Transform(carla.Location(60, 0, 70), carla.Rotation(pitch=-35, yaw=-60))), ("aerial1", carla.Transform(carla.Location(330, 80, 70), carla.Rotation(pitch=-35, yaw=-150)))]
for name, tf in V:
    cam = w.spawn_actor(cam_bp, tf); img = []; cam.listen(lambda im: img.append(im)); time.sleep(2.5)
    cv2.imwrite(f"{out}/{name}.jpg", np.frombuffer(img[-1].raw_data, np.uint8).reshape(720, 1280, 4)[:, :, :3]); cam.stop(); print(name)
