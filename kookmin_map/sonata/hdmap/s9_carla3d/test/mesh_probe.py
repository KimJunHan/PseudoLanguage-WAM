"""색 텍스처·메시 후보 시험: 경로 옆에 후보를 놓고 카메라로 찍음 (월드는 시험 뒤 다시 불러옴)"""
import carla, math, time, sys, numpy as np, cv2
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world(); s = w.get_settings(); s.synchronous_mode = False; w.apply_settings(s)
bl = w.get_blueprint_library(); m = w.get_map()
wp = m.get_waypoint(carla.Location(118, -70, 0), project_to_road=True).next(60.0)[0]; t = wp.transform; f = t.get_forward_vector(); r = t.get_right_vector()
def at(fw, rt, dz=0.0): return carla.Location(t.location.x + f.x * fw + r.x * rt, t.location.y + f.y * fw + r.y * rt, t.location.z + dz)
C = [("/Engine/BasicShapes/Plane.Plane", 2.0, 12, -1.5, 0.05, (40, 140, 40)),
     ("/Game/Carla/Static/Other/SM_Plane.SM_Plane", 0.02, 12, 1.5, 0.05, (40, 140, 40)),
     ("/Engine/BasicShapes/Cube.Cube", 1.0, 17, -1.5, 0.5, (200, 60, 60)),
     ("/Game/Carla/Static/SideWalk/SideWalk/Town02_SideWalk/SM_Template_Map_Floor.SM_Template_Map_Floor", 0.05, 17, 1.5, 0.05, (200, 60, 60)),
     ("/Game/Carla/Static/SideWalk/curb.curb", 1.0, 22, -1.5, 0.0, None),
     ("/Game/Carla/Static/Building/SM_House10.SM_House10", 0.3, 30, 1.5, 0.0, (60, 60, 200)),
     ("/Game/Carla/Static/Vegetation/Bushes/SM_Bush_M_v4.SM_Bush_M_v4", 1.0, 22, 1.5, 0.0, None)]
for mesh, sc, fw, rt, dz, col in C:
    bp = bl.find("static.prop.mesh"); bp.set_attribute("mesh_path", mesh); bp.set_attribute("scale", str(sc))
    before = set(w.get_names_of_all_objects())
    a = w.try_spawn_actor(bp, carla.Transform(at(fw, rt, dz), carla.Rotation(yaw=t.rotation.yaw)))
    time.sleep(0.3); new = sorted(set(w.get_names_of_all_objects()) - before)
    print(mesh.split("/")[-1], "spawn", a is not None, "names", new[:3])
    if col and new:
        tx = carla.TextureColor(16, 16)
        for i in range(16):
            for j in range(16): tx.set(i, j, carla.Color(*col, 255))
        w.apply_color_texture_to_objects(new, carla.MaterialParameter.Diffuse, tx)
cam_bp = bl.find("sensor.camera.rgb"); cam_bp.set_attribute("image_size_x", "1280"); cam_bp.set_attribute("image_size_y", "720"); cam_bp.set_attribute("fov", "90")
cam = w.spawn_actor(cam_bp, carla.Transform(at(4, 0.0, 3.0), carla.Rotation(pitch=-15, yaw=t.rotation.yaw)))
img = []; cam.listen(lambda im: img.append(im)); time.sleep(3.0)
im = img[-1]; a_ = np.frombuffer(im.raw_data, np.uint8).reshape(720, 1280, 4)[:, :, :3]; cv2.imwrite(sys.argv[1], a_); cam.stop(); print("saved", sys.argv[1])
