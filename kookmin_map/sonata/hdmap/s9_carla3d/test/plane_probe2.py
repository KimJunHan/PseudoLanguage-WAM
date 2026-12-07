import carla, time, sys, numpy as np, cv2
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world(); bl = w.get_blueprint_library(); m = w.get_map()
wp = m.get_waypoint(carla.Location(118, -70, 0), project_to_road=True).next(100.0)[0].previous(40.0)[0]; t = wp.transform; f = t.get_forward_vector(); r = t.get_right_vector()
def at(fw, rt, dz=0.0): return carla.Location(t.location.x + f.x * fw + r.x * rt, t.location.y + f.y * fw + r.y * rt, t.location.z + dz)
def spawn(mesh, sc, loc, rot):
    bp = bl.find("static.prop.mesh"); bp.set_attribute("mesh_path", mesh); bp.set_attribute("scale", str(sc)); b0 = set(w.get_names_of_all_objects())
    a = w.try_spawn_actor(bp, carla.Transform(loc, rot)); time.sleep(0.3); return a, sorted(set(w.get_names_of_all_objects()) - b0)
def tex(n, fn):
    tx = carla.TextureColor(n, n)
    for i in range(n):
        for j in range(n): tx.set(i, j, carla.Color(*fn(i, j), 255))
    return tx
win = tex(64, lambda i, j: (64, 86, 108) if (j % 16 > 4 and j % 16 < 12 and i % 8 > 1) else (208, 206, 200))
mark = tex(32, lambda i, j: (220, 40, 40) if (i < 16 and j < 16) else ((40, 40, 220) if i < 16 else (240, 240, 240)))   # 방향 표시: 왼위 빨강
P = "/Game/Carla/Static/Other/SM_Plane.SM_Plane"; y = t.rotation.yaw
for fw, rt, rot, tx in [(12, -2.5, carla.Rotation(yaw=y), mark), (12, 2.5, carla.Rotation(yaw=y + 180), mark),
                        (20, -2.5, carla.Rotation(yaw=y + 90), win), (20, 2.5, carla.Rotation(yaw=y - 90), win),
                        (8, 0, carla.Rotation(yaw=y, pitch=90), mark), (8, 4.5, carla.Rotation(yaw=y, pitch=-90), mark)]:
    a, n = spawn(P, 0.3, at(fw, rt, 1.6), rot); w.apply_color_texture_to_objects(n, carla.MaterialParameter.Diffuse, tx)
cam_bp = bl.find("sensor.camera.rgb"); cam_bp.set_attribute("image_size_x", "1280"); cam_bp.set_attribute("image_size_y", "720")
cam = w.spawn_actor(cam_bp, carla.Transform(at(0, 0.0, 5.0), carla.Rotation(pitch=-20, yaw=y)))
img = []; cam.listen(lambda im: img.append(im)); time.sleep(3.0)
im = img[-1]; cv2.imwrite(sys.argv[1], np.frombuffer(im.raw_data, np.uint8).reshape(720, 1280, 4)[:, :, :3]); cam.stop()
