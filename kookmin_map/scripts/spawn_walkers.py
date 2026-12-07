"""CARLA 에 보행자를 생성해 인도를 따라 걷게 한다 (Autoware 연동 중 sync mode — tick 은 interface 가 함).

- AI 컨트롤러(controller.ai.walker)는 이 구성에서 보행자가 제자리에 서 있기만 했고(sync mode, 2026-11-19),
  ray-cast LiDAR 에도 맞지 않는다. 그래서 WalkerControl 로 직접 움직인다: 가까운 인도(Sidewalk) waypoint 의
  다음/이전 점을 향해 걷고, 일정 확률로 차도를 가로질러 맞은편 인도로 건넌다.
- interface 의 load_world 가 끝나고 ego_vehicle 이 생긴 뒤 생성하며, world 가 재로딩되어 보행자가 사라지면 다시 만든다.
- 종료(SIGTERM/SIGINT) 시 자신이 만든 보행자를 제거한다. 시작 시 이전 실행의 잔여 보행자도 정리한다.

    python scripts/spawn_walkers.py --n 60 [--cross 0.03]
"""
import argparse
import math
import os
import random
import signal
import time

import carla


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 2000)))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--cross", type=float, default=0.002, help="갱신(0.5 s)마다 차도 횡단을 시작할 확률")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    client = carla.Client(a.host, a.port)
    client.set_timeout(30.0)
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    world, walkers, state = None, [], {}
    try:
        while not stop:
            if world is None or not walkers or not list(client.get_world().get_actors(walkers[:5])):
                world = wait_ego_world(client, stop)
                if world is None:
                    break
                walkers = spawn(client, world, a, rng)
                state = {w: dict(sign=rng.choice((1, -1)), cross_until=0.0, cross_dir=None,
                                 speed=rng.uniform(1.0, 1.6)) for w in walkers}
            step(client, world, walkers, state, a, rng)
            time.sleep(0.5)
    finally:
        if walkers:
            client.apply_batch_sync([carla.command.DestroyActor(i) for i in walkers])
        print("walkers removed", flush=True)


def wait_ego_world(client, stop):
    """interface 가 world 를 로딩하고 ego_vehicle 을 만든 뒤의 world 를 반환."""
    while not stop:
        try:
            world = client.get_world()
            world.wait_for_tick(5.0)                  # sync mode: 새 클라이언트는 첫 tick 뒤에 actor 가 보인다
            if any(v.attributes.get("role_name") == "ego_vehicle" for v in world.get_actors().filter("vehicle.*")):
                return world
        except RuntimeError:
            pass
        time.sleep(2.0)
    return None


def spawn(client, world, a, rng):
    old = [x.id for x in world.get_actors() if x.type_id.startswith(("walker.", "controller.ai.walker"))]
    if old:
        client.apply_batch_sync([carla.command.DestroyActor(i) for i in old])
        print(f"removed {len(old)} stale walker actors", flush=True)
    bps = list(world.get_blueprint_library().filter("walker.pedestrian.*"))
    batch = []
    for _ in range(a.n):
        loc = world.get_random_location_from_navigation()
        if loc is None:
            continue
        bp = rng.choice(bps)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        batch.append(carla.command.SpawnActor(bp, carla.Transform(loc + carla.Location(z=1.0))))
    walkers = [r.actor_id for r in client.apply_batch_sync(batch) if not r.error]
    for _ in range(50):                                # 새 actor 는 다음 tick snapshot 부터 보인다
        world.wait_for_tick()
        if len(world.get_actors(walkers)) >= len(walkers):
            break
    print(f"spawned {len(walkers)} walkers (WalkerControl, sidewalk-following)", flush=True)
    return walkers


def step(client, world, walkers, state, a, rng):
    m = world.get_map()
    now = time.time()
    cmds = []
    for actor in world.get_actors(walkers):
        st = state.get(actor.id)
        if st is None:
            continue
        loc = actor.get_location()
        if now < st["cross_until"]:                    # 횡단 중: 정해 둔 방향 유지
            d = st["cross_dir"]
        else:
            wp = m.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
            if wp is None:
                continue
            if loc.distance(wp.transform.location) > 2.5:   # 인도에서 벗어남 → 가장 가까운 인도로 복귀
                tgt = wp.transform.location
            else:
                nxt = wp.next(3.0) if st["sign"] > 0 else wp.previous(3.0)
                if not nxt:
                    st["sign"] *= -1
                    continue
                tgt = rng.choice(nxt).transform.location
                if rng.random() < a.cross:             # 차도 횡단 시작: 인도 진행방향의 수직(차도 쪽)
                    r = wp.transform.get_right_vector()
                    drv = m.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                    to_road = (drv.transform.location - loc) if drv is not None else r
                    s = 1.0 if (r.x * to_road.x + r.y * to_road.y) > 0 else -1.0
                    st["cross_dir"] = carla.Vector3D(s * r.x, s * r.y, 0.0)
                    st["cross_until"] = now + rng.uniform(6.0, 10.0) * 4   # sim 이 1/4 속도로 돌 수 있어 벽시계 여유
                    tgt = None
            if tgt is None:
                d = st["cross_dir"]
            else:
                v = tgt - loc
                n = math.hypot(v.x, v.y) or 1.0
                d = carla.Vector3D(v.x / n, v.y / n, 0.0)
        cmds.append(carla.command.ApplyWalkerControl(actor.id, carla.WalkerControl(d, st["speed"])))
    if cmds:
        client.apply_batch(cmds)


if __name__ == "__main__":
    main()
