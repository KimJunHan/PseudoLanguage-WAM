import carla, time, sys, math, numpy as np, cv2
def M(r): return np.array(carla.Transform(carla.Location(), r).get_matrix())[:3, :3]
def rot_from(R):                      # UE 회전 행렬(열 = 로컬 축의 월드 방향) → carla.Rotation
    p = math.degrees(math.asin(np.clip(R[2, 0], -1, 1))); y = math.degrees(math.atan2(R[1, 0], R[0, 0])); r = math.degrees(math.atan2(-R[2, 1], R[2, 2]))
    return carla.Rotation(pitch=p, yaw=y, roll=r)
rng = np.random.default_rng(0); err = 0
for _ in range(200):
    r0 = carla.Rotation(pitch=float(rng.uniform(-80, 80)), yaw=float(rng.uniform(-180, 180)), roll=float(rng.uniform(-180, 180))); err = max(err, np.abs(M(rot_from(M(r0))) - M(r0)).max())
print("round-trip max err", err)
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world(); bl = w.get_blueprint_library(); m = w.get_map()
wp = m.get_waypoint(carla.Location(118, -70, 0), project_to_road=True).next(100.0)[0].previous(40.0)[0]; t = wp.transform; f = t.get_forward_vector(); r = t.get_right_vector()
def at(fw, rt, dz=0.0): return carla.Location(t.location.x + f.x * fw + r.x * rt, t.location.y + f.y * fw + r.y * rt, t.location.z + dz)
def spawn(mesh, sc, loc, rot, col):
    bp = bl.find("static.prop.mesh"); bp.set_attribute("mesh_path", mesh); bp.set_attribute("scale", str(sc)); b0 = set(w.get_names_of_all_objects())
    a = w.try_spawn_actor(bp, carla.Transform(loc, rot)); time.sleep(0.3); n = sorted(set(w.get_names_of_all_objects()) - b0)
    if col:
        tx = carla.TextureColor(4, 4)
        for i in range(4):
            for j in range(4): tx.set(i, j, carla.Color(*col, 255))
        w.apply_color_texture_to_objects(n, carla.MaterialParameter.Diffuse, tx)
    return a
P = "/Game/Carla/Static/Other/SM_Plane.SM_Plane"; base = M(carla.Rotation(pitch=-90))
spawn("/Engine/BasicShapes/Plane.Plane", 1.0, at(10, 0, 0.3), carla.Rotation(yaw=t.rotation.yaw), None)      # 1 m 기준
spawn(P, 0.2, at(10, 0, 0.2), rot_from(M(carla.Rotation(yaw=t.rotation.yaw)) @ base), (220, 40, 40))      # 수평 (2 m 예상)
tilt = M(carla.Rotation(pitch=0, roll=25)); spawn(P, 0.2, at(16, 0, 1.2), rot_from(tilt @ base), (40, 40, 220))   # 오른쪽으로 25° 기울임
cam_bp = bl.find("sensor.camera.rgb"); cam_bp.set_attribute("image_size_x", "1000"); cam_bp.set_attribute("image_size_y", "1000"); cam_bp.set_attribute("fov", "40")
cam = w.spawn_actor(cam_bp, carla.Transform(at(13, 0, 20.0), carla.Rotation(pitch=-90, yaw=t.rotation.yaw)))
img = []; cam.listen(lambda im: img.append(im)); time.sleep(3.0)
cv2.imwrite(sys.argv[1], np.frombuffer(img[-1].raw_data, np.uint8).reshape(1000, 1000, 4)[:, :, :3]); cam.stop()
cam2 = w.spawn_actor(cam_bp, carla.Transform(at(16, -12, 2.0), carla.Rotation(pitch=-3, yaw=t.rotation.yaw + 90)))
img2 = []; cam2.listen(lambda im: img2.append(im)); time.sleep(3.0)
cv2.imwrite(sys.argv[1].replace(".jpg", "_side.jpg"), np.frombuffer(img2[-1].raw_data, np.uint8).reshape(1000, 1000, 4)[:, :, :3]); cam2.stop()
