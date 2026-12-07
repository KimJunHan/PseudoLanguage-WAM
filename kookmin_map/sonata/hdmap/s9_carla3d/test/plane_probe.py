"""SM_Plane 크기·세운 면(앞/뒤)·창 무늬 텍스처, 색 입히는 정육면체 후보 시험"""
import carla, time, sys, numpy as np, cv2
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world(); bl = w.get_blueprint_library(); m = w.get_map()
wp = m.get_waypoint(carla.Location(118, -70, 0), project_to_road=True).next(100.0)[0]; t = wp.transform; f = t.get_forward_vector(); r = t.get_right_vector()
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
P = "/Game/Carla/Static/Other/SM_Plane.SM_Plane"
a, n = spawn(P, 1.0, at(14, 0, 0.05), carla.Rotation(yaw=t.rotation.yaw)); bb = a.bounding_box; print("SM_Plane x0.1 bbox extent", bb.extent, "names", n)
w.apply_color_texture_to_objects(n, carla.MaterialParameter.Diffuse, tex(8, lambda i, j: (40, 140, 40)))
# 세운 면 두 장: 앞면이 카메라를 향함 / 뒤면이 향함
for k, (pitch, rt) in enumerate([(90, -4.0), (-90, 4.0)]):
    a, n = spawn(P, 0.1, at(30, rt, 3.0), carla.Rotation(yaw=t.rotation.yaw, pitch=pitch)); w.apply_color_texture_to_objects(n, carla.MaterialParameter.Diffuse, win)
for k, mesh in enumerate(["/Game/Carla/Static/RoadLine/SM_BassicTrafficLineCube_trafficlineCube.SM_BassicTrafficLineCube_trafficlineCube",
                          "/Game/Carla/Static/Building/00_Opt/SM_RailingCube_Opt.SM_RailingCube_Opt"]):
    a, n = spawn(mesh, 1.0, at(10, -2 + 4 * k, 0.1), carla.Rotation(yaw=t.rotation.yaw)); print(mesh.split(".")[-1], "bbox", a.bounding_box.extent if a else None)
    if n: w.apply_color_texture_to_objects(n, carla.MaterialParameter.Diffuse, tex(8, lambda i, j: (200, 60, 60)))
cam_bp = bl.find("sensor.camera.rgb"); cam_bp.set_attribute("image_size_x", "1280"); cam_bp.set_attribute("image_size_y", "720")
cam = w.spawn_actor(cam_bp, carla.Transform(at(0, 0.0, 3.0), carla.Rotation(pitch=-10, yaw=t.rotation.yaw)))
img = []; cam.listen(lambda im: img.append(im)); time.sleep(3.0)
im = img[-1]; cv2.imwrite(sys.argv[1], np.frombuffer(im.raw_data, np.uint8).reshape(720, 1280, 4)[:, :, :3]); cam.stop()
