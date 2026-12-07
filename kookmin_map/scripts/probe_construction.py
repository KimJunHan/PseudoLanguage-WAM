"""공사 구간 소품별 HiP-AD 검출 거리 측정 (오프라인: Autoware 스택이 꺼진 상태에서 실행, 자체 sync tick).

ego 를 직선 차로를 따라 일정 속도로 순간이동(물리 off)시키며 6캠 → HiP-AD 추론, 각 소품 GT 위치 3 m 안의
검출(모든 클래스, score ≥ 0.1)을 거리별로 기록한다.

    python scripts/probe_construction.py [--props static.prop.trafficwarning,...] [--speed 13]
"""
import argparse
import os
import queue
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import calib  # noqa: E402
from hipad_runner import HipadRunner  # noqa: E402


def main():
    import carla
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 2000)))
    ap.add_argument("--props", default="static.prop.constructioncone,static.prop.trafficwarning,"
                                       "static.prop.streetbarrier,static.prop.warningconstruction,layout")
    ap.add_argument("--speed", type=float, default=13.0)
    ap.add_argument("--start", type=float, default=80.0)
    a = ap.parse_args()
    runner = HipadRunner(lite="S1") if "lite" in HipadRunner.__init__.__code__.co_varnames else HipadRunner()
    client = carla.Client(a.host, a.port)
    client.set_timeout(60.0)
    world = client.load_world("Town01")
    world.set_weather(carla.WeatherParameters.ClearNoon)
    st = world.get_settings()
    st.synchronous_mode, st.fixed_delta_seconds = True, 0.05
    world.apply_settings(st)
    m, bl = world.get_map(), world.get_blueprint_library()
    names = {b.id for b in bl.filter("static.prop.*")}
    # 긴 직선 차로 찾기
    start = None
    for sp in m.get_spawn_points():
        wp = m.get_waypoint(sp.location)
        ok, w = True, wp
        for _ in range(int((a.start + 20) / 2)):
            n = w.next(2.0)
            if not n or n[0].is_junction or abs((n[0].transform.rotation.yaw - wp.transform.rotation.yaw + 180) % 360 - 180) > 3:
                ok = False
                break
            w = n[0]
        if ok and not wp.is_junction:
            start = wp
            break
    assert start is not None, "직선 차로 없음"
    tgt = start.next(a.start)[0]
    tf, hw = tgt.transform, tgt.lane_width / 2

    def off(right=0.0, fwd=0.0, z=0.0):
        r, f, l = tf.get_right_vector(), tf.get_forward_vector(), tf.location
        return carla.Location(l.x + r.x * right + f.x * fwd, l.y + r.y * right + f.y * fwd, l.z + z)

    actors = []
    ego = world.spawn_actor(bl.find("vehicle.lincoln.mkz_2020"),
                            carla.Transform(start.transform.location + carla.Location(z=0.3), start.transform.rotation))
    ego.set_simulate_physics(False)
    actors.append(ego)
    qs = {}
    for name, c in calib.DEFAULT_CAMS.items():
        bp = bl.find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(calib.IMG_W))
        bp.set_attribute("image_size_y", str(calib.IMG_H))
        bp.set_attribute("fov", str(c["fov"]))
        s = world.spawn_actor(bp, carla.Transform(carla.Location(c["x"], c["y"], c["z"]),
                                                  carla.Rotation(pitch=c["pitch"], yaw=c["yaw"])), attach_to=ego)
        q = queue.Queue()
        s.listen(q.put)
        qs[name] = q
        actors.append(s)
    cb = calib.build()
    step = 0
    try:
        for prop in a.props.split(","):
            if prop == "layout":                         # scenarios.py construction 배치 그대로
                spec = [("static.prop.constructioncone", f, r, None) for f, r in
                        [(-8, hw - 0.3), (-5, hw - 0.9), (-2, hw - 1.5), (0, hw - 1.8), (3, hw - 1.8), (6, hw - 1.8)]]
                spec.append(("static.prop.trafficwarning", 1.5, hw - 0.9, tf.rotation))
            elif prop in names:
                spec = [(prop, 0.0, hw - 1.2, tf.rotation)]
            else:
                print(f"{prop}: blueprint 없음")
                continue
            objs = []
            for bpid, f, r, rot in spec:
                o = world.try_spawn_actor(bl.find(bpid), carla.Transform(off(r, f, 0.1), rot or carla.Rotation()))
                if o:
                    objs.append(o)
            world.tick()
            for q in qs.values():
                while not q.empty():
                    q.get()
            first, rows = {}, []
            d = a.start + 10.0
            step += 400                                  # 시간적 상태 분리 (> max_time_interval)
            while d > -2.0:
                loc = start.next(max(a.start + 10.0 - d, 0.01))[0].transform if d < a.start + 10.0 else start.transform
                ego.set_transform(carla.Transform(loc.location + carla.Location(z=0.3), loc.rotation))
                world.tick()
                imgs = {}
                for name, q in qs.items():
                    im = q.get(timeout=10.0)
                    imgs[name] = np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)[:, :, :3].copy()
                T = np.array(ego.get_transform().get_matrix())
                out = runner.infer(imgs, cb, step, speed=a.speed, score_thr=0.1)
                step += 1
                for o in objs:
                    g = calib.carla_to_lidar(T, [[o.get_location().x, o.get_location().y, o.get_location().z]])[0]
                    if g[1] < 1.0:
                        continue
                    best = None
                    for b, nm, sc in zip(out["boxes"], out["names"], out["scores"]):
                        if np.hypot(b[0] - g[0], b[1] - g[1]) < 3.0 and (best is None or sc > best[1]):
                            best = (nm, float(sc))
                    if best:
                        k = (o.type_id, best[0])
                        first.setdefault(o.id, (o.type_id, g[1], best))
                        rows.append((o.type_id, round(g[1]), best[0], best[1]))
                d -= a.speed * 0.05 * 2                    # 0.1 s 마다 (카메라 10 Hz 와 같게 2 tick 분 전진)
            print(f"== {prop}: {len(objs)} actors")
            for oid, (tid, y, (nm, sc)) in sorted(first.items(), key=lambda kv: -kv[1][1]):
                n_at = [r for r in rows if r[0] == tid]
                print(f"   {tid:32s} 첫 검출 {y:5.1f} m as {nm} ({sc:.2f})")
            # 거리 구간별 검출률 (소품 종류별)
            for tid in sorted({o.type_id for o in objs}):
                hits = {}
                for r in rows:
                    if r[0] == tid and r[3] >= 0.3:
                        hits.setdefault(r[1] // 10 * 10, set()).add(r[2])
                print(f"   {tid:32s} score≥0.3 검출된 거리구간: " +
                      ", ".join(f"{k}-{k + 10}m:{'/'.join(sorted(v))}" for k, v in sorted(hits.items(), reverse=True)))
            client.apply_batch_sync([carla.command.DestroyActor(o.id) for o in objs])
            world.tick()
    finally:
        for s in actors[1:]:
            s.stop()
        client.apply_batch_sync([carla.command.DestroyActor(x.id) for x in actors[::-1]])
        st.synchronous_mode = False
        world.apply_settings(st)


if __name__ == "__main__":
    main()
