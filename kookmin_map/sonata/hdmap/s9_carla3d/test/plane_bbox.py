import carla, time
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world(); bl = w.get_blueprint_library()
for i, sc in enumerate([0.14, 0.6, 1.0]):
    bp = bl.find("static.prop.mesh"); bp.set_attribute("mesh_path", "/Game/Carla/Static/Other/SM_Plane.SM_Plane"); bp.set_attribute("scale", str(sc))
    a = w.spawn_actor(bp, carla.Transform(carla.Location(3000 + 50 * i, 3000, 400), carla.Rotation())); time.sleep(0.3)
    bb = a.bounding_box; print(f"scale {sc}: bbox center {bb.location}  extent {bb.extent}")
