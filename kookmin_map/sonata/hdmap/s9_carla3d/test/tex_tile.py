# SM_Plane 에 무늬 텍스처를 칠했을 때 한 판에 몇 번 반복되는지 (크기별) 확인
import carla, math, time, sys, numpy as np, cv2
c = carla.Client("localhost", 2100); c.set_timeout(120); w = c.get_world(); bl = w.get_blueprint_library()
X0, Y0, Z0 = 3000.0, 3000.0, 300.0
N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
tx = carla.TextureColor(N, N)
for i in range(N):
    for j in range(N):
        glass = (j >= N // 2) and (i % (N // 2) >= 1)              # 위쪽 절반 = 유리(가장자리 1 px 벽), 아래 절반 = 벽
        cl = (40, 70, 140) if glass else (220, 200, 170)
        if i == 0 and j == 0: cl = (255, 0, 0)                      # (0,0) 표식
        tx.set(i, j, carla.Color(*cl, 255))
for k, sc in enumerate([0.3, 0.6, 1.0]):
    bp = bl.find("static.prop.mesh"); bp.set_attribute("mesh_path", "/Game/Carla/Static/Other/SM_Plane.SM_Plane"); bp.set_attribute("scale", str(sc))
    b0 = set(w.get_names_of_all_objects())
    w.spawn_actor(bp, carla.Transform(carla.Location(X0, Y0 - 20 + 14 * k, Z0), carla.Rotation(yaw=0)))   # −X 면이 카메라(−X 쪽)로
    time.sleep(0.5); nm = sorted(set(w.get_names_of_all_objects()) - b0)
    w.apply_color_texture_to_objects(nm, carla.MaterialParameter.Diffuse, tx)
cb = bl.find("sensor.camera.rgb"); cb.set_attribute("image_size_x", "1280"); cb.set_attribute("image_size_y", "720")
cam = w.spawn_actor(cb, carla.Transform(carla.Location(X0 - 30, Y0 - 6, Z0), carla.Rotation(yaw=0)))
img = []; cam.listen(lambda im: img.append(im)); time.sleep(4.0); cam.stop()
cv2.imwrite(sys.argv[1], np.frombuffer(img[-1].raw_data, np.uint8).reshape(720, 1280, 4)[:, :, :3])
