"""세운 SM_Plane: 어느 쪽 면에 칠이 먹는지 + 실제 렌더 색 (회색 200,196,188 / 초록 60,100,40)"""
import carla, time, sys, math, numpy as np, cv2
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world(); bl = w.get_blueprint_library(); m = w.get_map()
t = m.get_waypoint(carla.Location(310, 9, 0), project_to_road=True).next(20)[0].transform; f = t.get_forward_vector(); r = t.get_right_vector(); y = t.rotation.yaw
def at(fw, rt, dz=0.0): return carla.Location(t.location.x + f.x * fw + r.x * rt, t.location.y + f.y * fw + r.y * rt, t.location.z + dz)
def tex(col):
    tx = carla.TextureColor(4, 4)
    for i in range(4):
        for j in range(4): tx.set(i, j, carla.Color(*col, 255))
    return tx
def spawn(loc, rot, col, sc=0.3):
    bp = bl.find("static.prop.mesh"); bp.set_attribute("mesh_path", "/Game/Carla/Static/Other/SM_Plane.SM_Plane"); bp.set_attribute("scale", str(sc)); b0 = set(w.get_names_of_all_objects())
    a = w.try_spawn_actor(bp, carla.Transform(loc, rot)); time.sleep(0.3); n = sorted(set(w.get_names_of_all_objects()) - b0); w.apply_color_texture_to_objects(n, carla.MaterialParameter.Diffuse, tex(col)); return n
# 카메라는 도로 위, +forward 를 봄. 판 4장: yaw = y (X 가 카메라 반대쪽), y+180 (X 가 카메라 쪽) × 회색/초록
spawn(at(12, -2.0, 1.5), carla.Rotation(yaw=y), (200, 196, 188)); spawn(at(12, 2.0, 1.5), carla.Rotation(yaw=y + 180), (200, 196, 188))
spawn(at(18, -2.0, 1.5), carla.Rotation(yaw=y), (60, 100, 40)); spawn(at(18, 2.0, 1.5), carla.Rotation(yaw=y + 180), (60, 100, 40))
cam_bp = bl.find("sensor.camera.rgb"); cam_bp.set_attribute("image_size_x", "1280"); cam_bp.set_attribute("image_size_y", "720")
cam = w.spawn_actor(cam_bp, carla.Transform(at(0, 0, 1.6), carla.Rotation(yaw=y)))
img = []; cam.listen(lambda im: img.append(im)); time.sleep(3.0); a_ = np.frombuffer(img[-1].raw_data, np.uint8).reshape(720, 1280, 4)[:, :, :3]
cv2.imwrite(sys.argv[1], a_); cam.stop()
