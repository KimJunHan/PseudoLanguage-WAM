import carla, time
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world(); bl = w.get_blueprint_library()
V = "/Game/Carla/Static/Vegetation/"
names = ["Trees/SM_Maple_L_v3", "Trees/SM_Maple_S_v8", "Trees/SM_Oak_M_v1", "Trees/SM_Oak_S_v2", "Trees/SM_Ash_02", "Trees/SM_Sassafras_02", "Trees/SM_Pine_M_v1",
         "Trees/SM_Pine_M_v6", "Trees/SM_Pine_S_v5", "Trees/SM_Maple_L_v7", "Trees/SM_Aporosa", "Bushes/SM_Bush_L_v2", "Bushes/SM_Bush_M_v4", "Bushes/SM_Hedge_01", "Bushes/SM_Cypress_Bush"]
for i, n in enumerate(names):
    bp = bl.find("static.prop.mesh"); bp.set_attribute("mesh_path", V + n + "." + n.split("/")[-1]); bp.set_attribute("scale", "1.0")
    a = w.try_spawn_actor(bp, carla.Transform(carla.Location(2000 + 40 * i, 2000, 500)))
    time.sleep(0.2); e = a.bounding_box.extent if a else None
    print(f"{n:28s} " + (f"w {2 * e.x:5.1f} d {2 * e.y:5.1f} h {2 * e.z:5.1f} center z {a.bounding_box.location.z:5.1f}" if e else "spawn fail"))
