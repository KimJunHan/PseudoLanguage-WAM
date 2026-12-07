"""환경 검증: CARLA 접속 → ego + 6캠 스폰 → HiP-AD 추론 → 검출 결과 출력.

    python smoke_test.py --frames 20            # CARLA 서버 필요
    python smoke_test.py --dummy                # CARLA 없이 모델 로드/forward만 확인
"""
import argparse
import os
import queue
import random

import numpy as np

import calib
from hipad_runner import HipadRunner


def run_dummy(runner, n):
    imgs = {c: np.zeros((calib.IMG_H, calib.IMG_W, 3), np.uint8) for c in calib.CAMERA}
    cb = calib.build()
    for i in range(n):
        out = runner.infer(imgs, cb, i)
    print(f"[dummy] forward OK, det={len(out['boxes'])}")


def run_carla(runner, n, host, port, town):
    import carla
    client = carla.Client(host, port)
    client.set_timeout(30.0)
    world = client.load_world(town) if town else client.get_world()
    st = world.get_settings()
    st.synchronous_mode, st.fixed_delta_seconds = True, 1.0 / 20
    world.apply_settings(st)
    actors = []
    try:
        bp_lib = world.get_blueprint_library()
        sps = world.get_map().get_spawn_points()
        ego = world.spawn_actor(bp_lib.find("vehicle.lincoln.mkz_2020"), sps[0])
        actors.append(ego)
        # 전방 20m 부근에 차량 1대
        tf = world.get_map().get_waypoint(sps[0].location).next(20.0)[0].transform
        tf.location.z += 0.5
        tgt = world.try_spawn_actor(random.choice(bp_lib.filter("vehicle.tesla.model3")), tf)
        if tgt:
            actors.append(tgt)

        qs = {}
        for name, c in calib.DEFAULT_CAMS.items():
            bp = bp_lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(calib.IMG_W))
            bp.set_attribute("image_size_y", str(calib.IMG_H))
            bp.set_attribute("fov", str(c["fov"]))
            t = carla.Transform(carla.Location(c["x"], c["y"], c["z"]),
                                carla.Rotation(pitch=c["pitch"], yaw=c["yaw"]))
            s = world.spawn_actor(bp, t, attach_to=ego)
            q = queue.Queue()
            s.listen(q.put)
            qs[name] = q
            actors.append(s)

        cb = calib.build()
        for i in range(n):
            world.tick()
            imgs = {}
            for name, q in qs.items():
                im = q.get(timeout=10.0)
                imgs[name] = np.frombuffer(im.raw_data, np.uint8).reshape(im.height, im.width, 4)[:, :, :3].copy()
            out = runner.infer(imgs, cb, i)
            if tgt:
                gt = calib.carla_to_lidar(np.array(ego.get_transform().get_matrix()),
                                          [[tgt.get_location().x, tgt.get_location().y, tgt.get_location().z]])[0]
                print(f"[{i:02d}] det={len(out['boxes'])} gt_range={np.hypot(gt[0], gt[1]):.2f}m")
            else:
                print(f"[{i:02d}] det={len(out['boxes'])}")
        for b, nme, s in zip(out["boxes"], out["names"], out["scores"]):
            print(f"  {nme:8s} {s:.2f} xyz=({b[0]:6.2f},{b[1]:6.2f},{b[2]:5.2f}) range={np.hypot(b[0], b[1]):.2f}")
    finally:
        for a in actors[::-1]:
            a.destroy()
        st.synchronous_mode = False
        world.apply_settings(st)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dummy", action="store_true")
    ap.add_argument("--frames", type=int, default=20)
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 2000)))
    ap.add_argument("--town", default="Town05")
    a = ap.parse_args()
    r = HipadRunner()
    run_dummy(r, 3) if a.dummy else run_carla(r, a.frames, a.host, a.port, a.town)
