import carla, math, time, sys, numpy as np, cv2
c = carla.Client("localhost", 2100); c.set_timeout(120); w = c.get_world(); bl = w.get_blueprint_library()
x, y, z, yw = 282.518, 73.789, 1.452, 399.1
th = math.radians(yw + 180); n = (math.cos(th), math.sin(th)); tg = (-n[1], n[0])
bp = bl.find("static.prop.mesh"); bp.set_attribute("mesh_path", "/Game/Carla/Static/Other/SM_Plane.SM_Plane"); bp.set_attribute("scale", "0.14")
b0 = set(w.get_names_of_all_objects())
for k, col in enumerate([(58, 78, 98), (230, 40, 40)]):
    w.spawn_actor(bp, carla.Transform(carla.Location(x + n[0] * 0.12 + tg[0] * (2.0 + 1.6 * k), y + n[1] * 0.12 + tg[1] * (2.0 + 1.6 * k), z + 1.6), carla.Rotation(yaw=yw)))
    time.sleep(0.3); nm = sorted(set(w.get_names_of_all_objects()) - b0); b0 |= set(nm)
    tx = carla.TextureColor(4, 4)
    for i in range(4):
        for j in range(4): tx.set(i, j, carla.Color(*col, 255))
    w.apply_color_texture_to_objects(nm, carla.MaterialParameter.Diffuse, tx)
cam_bp = bl.find("sensor.camera.rgb"); cam_bp.set_attribute("image_size_x", "1280"); cam_bp.set_attribute("image_size_y", "720")
cam = w.spawn_actor(cam_bp, carla.Transform(carla.Location(x + n[0] * 10, y + n[1] * 10, z + 1.5), carla.Rotation(yaw=math.degrees(th) + 180, pitch=-3)))
img = []; cam.listen(lambda im: img.append(im)); time.sleep(3.0)
cv2.imwrite(sys.argv[1], np.frombuffer(img[-1].raw_data, np.uint8).reshape(720, 1280, 4)[:, :, :3]); cam.stop()
