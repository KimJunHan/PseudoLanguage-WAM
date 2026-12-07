import carla, math
c = carla.Client("localhost", 2100); c.set_timeout(60); w = c.get_world()
A = w.get_actors().filter("static.prop.mesh"); print("mesh actors", len(A))
x, y, z = 282.518, 73.789, 1.452
for a in A:
    l = a.get_location()
    if math.hypot(l.x - x, l.y - y) < 2.5 and abs(l.z - z) < 6:
        print(a.id, a.attributes.get("mesh_path", "").split("/")[-1], a.attributes.get("scale"), round(l.x, 2), round(l.y, 2), round(l.z, 2), a.get_transform().rotation)
