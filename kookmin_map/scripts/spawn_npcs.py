"""ego 앞 차선에 정지 차량 몇 대 스폰 (sync 모드: tick 은 autoware_carla_interface 가 한다)."""
import os, sys, carla
c = carla.Client(os.environ.get("CARLA_HOST", "localhost"), 2000); c.set_timeout(10)
w = c.get_world(); w.wait_for_tick(10.0)
ego = [a for a in w.get_actors().filter("vehicle.*") if a.attributes.get("role_name") == "ego_vehicle"][0]
m = w.get_map(); wp = m.get_waypoint(ego.get_location())
bps = w.get_blueprint_library()
plan = [(12, 0, "vehicle.tesla.model3"), (25, 0, "vehicle.audi.a2"), (18, 1, "vehicle.nissan.patrol")]  # (거리, 차선 옆, 모델)
for d, side, bp_id in plan:
    nxt = wp.next(d)
    if not nxt: continue
    t = nxt[0]
    if side:
        n = t.get_left_lane() or t.get_right_lane()
        if n: t = n
    tr = t.transform; tr.location.z += 0.3
    a = w.try_spawn_actor(bps.find(bp_id), tr)
    if a:
        a.set_simulate_physics(False)
        dx = tr.location.distance(ego.get_location())
        print(f"spawned {bp_id} id={a.id} at {dx:.1f} m from ego")
    else:
        print("spawn failed", bp_id, d)
