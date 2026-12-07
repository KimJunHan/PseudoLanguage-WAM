"""많은 판을 한 번에 칠할 때 되는지: n 장 격자를 띄워 칠하고 위에서 촬영"""
import carla, time, sys, numpy as np, cv2, math
c = carla.Client("localhost", 2100); c.set_timeout(300); w = c.get_world(); bl = w.get_blueprint_library()
def M(r): return np.array(carla.Transform(carla.Location(), r).get_matrix())[:3, :3]
bp = bl.find("static.prop.mesh"); bp.set_attribute("mesh_path", "/Game/Carla/Static/Other/SM_Plane.SM_Plane"); bp.set_attribute("scale", "0.1")
X0, Y0, Z0 = 1500.0, 1500.0, 300.0
res = []
for gi, n in enumerate([500, 3000, 6000]):
    b0 = set(w.get_names_of_all_objects()); k = int(math.ceil(math.sqrt(n)))
    cmds = [carla.command.SpawnActor(bp, carla.Transform(carla.Location(X0 + gi * 200 + (i % k) * 1.2, Y0 + (i // k) * 1.2, Z0), carla.Rotation(pitch=-90))) for i in range(n)]
    ok = 0
    for i in range(0, n, 1500): ok += sum(not r.error for r in c.apply_batch_sync(cmds[i:i + 1500]))
    t0 = time.time(); names = sorted(set(w.get_names_of_all_objects()) - b0); t1 = time.time()
    tx = carla.TextureColor(4, 4)
    for i in range(4):
        for j in range(4): tx.set(i, j, carla.Color(30, 60, 200, 255))
    for i in range(0, len(names), 2000): w.apply_color_texture_to_objects(names[i:i + 2000], carla.MaterialParameter.Diffuse, tx)
    print(f"n {n} spawned {ok} new names {len(names)} names time {t1 - t0:.1f}s paint {time.time() - t1:.1f}s", flush=True)
cam_bp = bl.find("sensor.camera.rgb"); cam_bp.set_attribute("image_size_x", "1500"); cam_bp.set_attribute("image_size_y", "600"); cam_bp.set_attribute("fov", "90")
cam = w.spawn_actor(cam_bp, carla.Transform(carla.Location(X0 + 240, Y0 + 45, Z0 + 180), carla.Rotation(pitch=-90)))
img = []; cam.listen(lambda im: img.append(im)); time.sleep(3.0)
cv2.imwrite(sys.argv[1], np.frombuffer(img[-1].raw_data, np.uint8).reshape(600, 1500, 4)[:, :, :3]); cam.stop()
