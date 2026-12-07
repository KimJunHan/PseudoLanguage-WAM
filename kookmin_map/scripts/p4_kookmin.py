#!/usr/bin/env python3
"""문제 4 캠퍼스 판: 국민대 지하 주차장(garage) vs 지상 평지(flat) 에 밀집 주차 차량·기둥 주변 보행자·이륜차 탑승자를 놓고
report/make_figs_p4.py 와 같은 스키마의 objects.csv 를 만든다 (라벨링 정책 GT / Ignore / Background 판단 근거).

    python scripts/p4_kookmin.py --out logs/p4k_garage --road garage --layouts 40
    python scripts/p4_kookmin.py --out logs/p4k_flat   --road flat   --layouts 40
    P4_TAG=_garage python report/make_figs_p4.py logs/p4k_garage

열: uid,town,weather,cls,type_id,dist,ext_l,ext_w,ext_h,lidar_pts,out_frac,out_max_m,in_front,box2d_area,box2d_in_img,vis_px,box2d_h
  + road, slot(parked/ped/rider), occ_static / occ_dynamic (2D 상자 안에서 객체 앞을 가린 픽셀 비율: 기둥·벽 / 차량·사람)
배치 actor 는 처음에 한 번 만들고 배치마다 위치만 옮긴다 (sync 모드 destroy 회피). 끝에 비동기로 돌린 뒤 정리.
월드: scripts/load_kookmin_world.py 로 먼저 올려 둘 것. 센서는 소나타 리그 (전방 카메라 + VLP-32C 모의).
"""
import argparse, csv, math, os, queue, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib  # noqa: E402
from p1_kookmin import along, find_sites, sonata_cams  # noqa: E402

TWO_W = {"vehicle.bh.crossbike": "bicycle", "vehicle.diamondback.century": "bicycle", "vehicle.gazelle.omafiets": "bicycle",
         "vehicle.vespa.zx125": "motorcycle", "vehicle.yamaha.yzf": "motorcycle", "vehicle.harley-davidson.low_rider": "motorcycle",
         "vehicle.kawasaki.ninja": "motorcycle"}
CARS = ["vehicle.hyundai.kona", "vehicle.kia.niro", "vehicle.toyota.prius", "vehicle.nissan.patrol", "vehicle.mini.cooper_s_2021",
        "vehicle.tesla.model3", "vehicle.audi.a2", "vehicle.mercedes.coupe_2020", "vehicle.lincoln.mkz_2020", "vehicle.ford.mustang",
        "vehicle.volkswagen.t2", "vehicle.carlamotors.carlacola"]


TAGS = {"pedestrian": [12], "bicycle": [19, 13], "motorcycle": [18, 13], "car": [14], "truck": [15, 14]}   # CARLA 0.9.15 의미 태그 (13 = rider)
GROUND = None


def cls_of(t):
    if t.startswith("walker"): return "pedestrian"
    if t in TWO_W: return TWO_W[t]
    if any(k in t for k in ("carlacola", "firetruck", "european_hgv", "ambulance")): return "truck"
    return "car"


def main():
    import carla
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--road", default="garage", choices=["garage", "flat"])
    ap.add_argument("--layouts", type=int, default=40); ap.add_argument("--sites", type=int, default=3)
    ap.add_argument("--n_park", type=int, default=16); ap.add_argument("--n_ped", type=int, default=8); ap.add_argument("--n_rider", type=int, default=3)
    ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=2100); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    cl = carla.Client(a.host, a.port); cl.set_timeout(60.0); world = cl.get_world(); cmap = world.get_map(); bl = world.get_blueprint_library()
    sites = [wp for _, wp in find_sites(world, a.sites, span=50.0)[a.road]]
    print(f"{a.road}: {len(sites)} sites", flush=True)
    st0 = world.get_settings(); st = world.get_settings(); st.synchronous_mode = True; st.fixed_delta_seconds = 0.05; world.apply_settings(st)
    actors = []; rows = []
    far = lambda k: carla.Transform(carla.Location(x=float(k) * 8.0, y=0.0, z=-200.0))  # noqa: E731
    try:
        ego = world.spawn_actor(bl.find("vehicle.lincoln.mkz_2020"), far(-1)); ego.set_simulate_physics(False); actors.append(ego)
        rig = sonata_cams(); cf = rig["CAM_FRONT"]; qs = {}
        def attach(bp, tf, name):
            s = world.spawn_actor(bp, tf, attach_to=ego); q = queue.Queue(); s.listen(q.put); qs[name] = q; actors.append(s); return s
        ctf = carla.Transform(carla.Location(cf["x"], cf["y"], cf["z"]), carla.Rotation(pitch=cf["pitch"], yaw=cf["yaw"]))
        b = bl.find("sensor.camera.instance_segmentation")
        for k, v in dict(image_size_x=calib.IMG_W, image_size_y=calib.IMG_H, fov=cf["fov"]).items(): b.set_attribute(k, str(v))
        inst_cam = attach(b, ctf, "INST")
        b = bl.find("sensor.camera.depth")
        for k, v in dict(image_size_x=calib.IMG_W, image_size_y=calib.IMG_H, fov=cf["fov"]).items(): b.set_attribute(k, str(v))
        attach(b, ctf, "DEPTH")
        b = bl.find("sensor.lidar.ray_cast_semantic")
        for k, v in dict(channels=32, range=100, points_per_second=1200000, rotation_frequency=20, upper_fov=15, lower_fov=-25).items(): b.set_attribute(k, str(v))
        lidar = attach(b, carla.Transform(carla.Location(1.285 - 1.42, 0.0, 1.70)), "LIDAR")
        f_px = calib.IMG_W / (2 * math.tan(math.radians(cf["fov"]) / 2))
        pool = []   # (actor, slot)
        have = {b.id for b in bl.filter("vehicle.*")}; cars = [c for c in CARS if c in have]
        for i in range(a.n_park):
            o = world.spawn_actor(bl.find(cars[i % len(cars)]), far(i)); o.set_simulate_physics(False); pool.append((o, "parked")); actors.append(o)
        peds = bl.filter("walker.pedestrian.*")
        # 보행자 대기 자리: 지하 −200 m 에 두면 (물리 켜짐) kill-Z 아래로 떨어져 사라짐 → 사이트에서 100 m 넘게 먼 지상 spawn point
        sps = [p_ for p_ in cmap.get_spawn_points() if min(p_.location.distance(w_.transform.location) for w_ in sites) > 100]
        ped_park = lambda k: carla.Transform(sps[k % len(sps)].location + carla.Location(x=1.5 * (k // len(sps)), z=1.0))  # noqa: E731
        for i in range(a.n_ped):
            bp = peds[int(rng.integers(len(peds)))]
            if bp.has_attribute("is_invincible"): bp.set_attribute("is_invincible", "true")
            o = world.try_spawn_actor(bp, ped_park(i))
            if o: pool.append((o, "ped")); actors.append(o)   # 보행자는 물리 끄면 충돌체가 빠져 LiDAR 에 안 잡힘
        tw = list(TWO_W)
        for i in range(a.n_rider):
            o = world.spawn_actor(bl.find(tw[i % len(tw)]), far(200 + i)); o.set_simulate_physics(False); pool.append((o, "rider")); actors.append(o)
        world.tick()
        for li in range(a.layouts):
            wp0 = sites[li % len(sites)]; t0 = wp0.transform; t0.location.z += 0.05; ego.set_transform(t0)
            used = []
            def place(o, d, lat, yaw_off):
                wp = along(cmap, wp0, d)
                if wp is None: return None
                tf = wp.transform; r = tf.get_right_vector(); zc = 0.05 + (o.bounding_box.extent.z if o.type_id.startswith("walker") else 0.0)   # walker 원점 = 상자 중심
                loc = tf.location + carla.Location(x=r.x * lat, y=r.y * lat, z=zc)
                if any(loc.distance(u) < 2.6 for u in used): return None
                hit = world.cast_ray(wp.transform.location + carla.Location(z=1.0), loc + carla.Location(z=1.0))   # 기둥·벽 안으로 넣지 않기
                if any(h.location.distance(loc + carla.Location(z=1.0)) > 0.8 for h in hit): return None
                used.append(loc); return carla.Transform(loc, carla.Rotation(yaw=tf.rotation.yaw + yaw_off))
            ok = {}
            for k, (o, slot) in enumerate(pool):
                tf_new = None   # 한 틱에 set_transform 두 번(대기→배치) 하면 walker 는 첫 번째만 반영돼 화면·LiDAR 에서 빠짐 → 한 번만
                for _ in range(8):
                    side = rng.choice([-1, 1])
                    if slot == "parked":   # 주차칸: 차로 옆 수직 주차(주차장) / 평행 주차(지상)
                        d, lat, yaw = rng.uniform(4, 45), side * (rng.uniform(3.6, 4.6) if a.road == "garage" else rng.uniform(2.6, 3.2)), (90 * side if a.road == "garage" else 0) + rng.normal(0, 4)
                    elif slot == "ped":    # 주차 차량 사이·기둥 옆
                        d, lat, yaw = rng.uniform(4, 40), side * rng.uniform(1.6, 5.0), rng.uniform(-180, 180)
                    else:                  # 이륜차 탑승자: 차로 위 또는 가장자리
                        d, lat, yaw = rng.uniform(6, 40), rng.uniform(-1.5, 1.5), rng.choice([0, 180]) + rng.normal(0, 10)
                    tf_new = place(o, float(d), float(lat), float(yaw))
                    if tf_new: ok[o.id] = True; break
                o.set_transform(tf_new or (ped_park(k) if slot == "ped" else far(k + 300 * (li % 2))))
            for _ in range(8): frame = world.tick()
            def latest(q):
                x = q.get(timeout=10.0)
                while x.frame < frame: x = q.get(timeout=10.0)
                return x
            inst, lid, dep = latest(qs["INST"]), latest(qs["LIDAR"]), latest(qs["DEPTH"])
            im = np.frombuffer(inst.raw_data, np.uint8).reshape(inst.height, inst.width, 4)
            sem = im[:, :, 2].astype(np.int32)                     # R = 의미 태그 (instance 의 G/B 는 actor id 가 아님 → 쓰지 않음)
            dm = np.frombuffer(dep.raw_data, np.uint8).reshape(dep.height, dep.width, 4).astype(np.float64)
            depth = (dm[:, :, 2] + dm[:, :, 1] * 256 + dm[:, :, 0] * 65536) / (256 ** 3 - 1) * 1000.0   # 카메라 광축 거리 [m]
            raw = np.frombuffer(lid.raw_data, dtype=np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("idx", "u4"), ("tag", "u4")]))
            Pl = np.c_[raw["x"], raw["y"], raw["z"]].astype(np.float64)
            Pw = (np.array(lidar.get_transform().get_matrix()) @ np.c_[Pl, np.ones(len(Pl))].T).T[:, :3]
            Tc_inv = np.array(inst_cam.get_transform().get_inverse_matrix()); etf = ego.get_transform(); el = etf.location
            for o, slot in pool:
                if o.id not in ok: continue
                otf = o.get_transform(); bb = o.bounding_box; ex = bb.extent
                dist = otf.location.distance(el)
                if dist > 60: continue
                sel = Pw[raw["idx"] == o.id]
                # 상자 밖 점 비율 (GT 상자 규약 확인): 객체 좌표로 옮겨 extent 와 비교
                out_frac = out_max = float("nan")
                if len(sel) >= 3:
                    Ti = np.array(otf.get_inverse_matrix()); q = (Ti @ np.c_[sel, np.ones(len(sel))].T).T[:, :3] - np.array([bb.location.x, bb.location.y, bb.location.z])
                    over = np.max(np.abs(q) - np.array([ex.x, ex.y, ex.z]), axis=1)
                    out_frac = float((over > 0.05).mean()); out_max = float(np.percentile(over, 99))
                verts = np.array([[v.x, v.y, v.z] for v in bb.get_world_vertices(otf)])
                c = (Tc_inv @ np.c_[verts, np.ones(8)].T).T
                in_front = int((c[:, 0] > 0.5).all()); area = inimg = vis = h2 = ""; occ_st = occ_dy = ""
                if in_front:
                    u = f_px * c[:, 1] / c[:, 0] + inst.width / 2; v = -f_px * c[:, 2] / c[:, 0] + inst.height / 2
                    full = (u.max() - u.min()) * (v.max() - v.min())
                    u0, u1 = int(max(0, u.min())), int(min(inst.width - 1, u.max())); v0, v1 = int(max(0, v.min())), int(min(inst.height - 1, v.max()))
                    if u1 > u0 and v1 > v0 and full > 0:
                        area = full; inimg = (u1 - u0) * (v1 - v0) / full; h2 = v.max() - v.min()
                        # 보이는 픽셀 = 상자 안 · 같은 의미 태그 · 깊이가 객체 상자 깊이 범위 안 (앞을 가린 같은 종류 객체는 깊이로 걸러짐)
                        zr = c[:, 0]; tags = TAGS[cls_of(o.type_id)]
                        roi_d = depth[v0:v1 + 1, u0:u1 + 1]; roi_s = sem[v0:v1 + 1, u0:u1 + 1]
                        vis = int((np.isin(roi_s, tags) & (roi_d > zr.min() - 0.3) & (roi_d < zr.max() + 0.3)).sum())
                        # 가림 원인 분리: 상자 안에서 객체보다 앞에 있는 픽셀이 정적 구조물(기둥·벽·천장 = 동적 태그 아님)인지 다른 차량·사람인지
                        front = roi_d < zr.min() - 0.3; dyn = np.isin(roi_s, [12, 13, 14, 15, 16, 18, 19]); npx = roi_d.size
                        occ_st = float((front & ~dyn).sum() / npx); occ_dy = float((front & dyn).sum() / npx)
                    else: in_front = 0
                rows.append(dict(uid=f"kookmin_{a.road}_{li:03d}", town="Kookmin", weather=a.road, cls=cls_of(o.type_id), type_id=o.type_id, dist=dist,
                                 ext_l=2 * ex.x, ext_w=2 * ex.y, ext_h=2 * ex.z, lidar_pts=int(len(sel)), out_frac=out_frac, out_max_m=out_max,
                                 in_front=in_front, box2d_area=area, box2d_in_img=inimg, vis_px=vis, box2d_h=h2, road=a.road, slot=slot, occ_static=occ_st, occ_dynamic=occ_dy))
            if os.environ.get("P4_DBG") and li == 0:
                import cv2
                dbg = (np.ascontiguousarray(im[:, :, :3]) // 3).copy(); dbg[sem == 12] = (0, 0, 255); dbg[sem == 14] = (90, 90, 90)
                for o, slot in pool:
                    if o.id not in ok: continue
                    vv = np.array([[q.x, q.y, q.z] for q in o.bounding_box.get_world_vertices(o.get_transform())]); cc = (Tc_inv @ np.c_[vv, np.ones(8)].T).T
                    if (cc[:, 0] > 0.5).all():
                        uu = f_px * cc[:, 1] / cc[:, 0] + inst.width / 2; vq = -f_px * cc[:, 2] / cc[:, 0] + inst.height / 2
                        cv2.rectangle(dbg, (int(uu.min()), int(vq.min())), (int(uu.max()), int(vq.max())), (0, 255, 255) if slot == "ped" else (255, 255, 255), 2)
                cv2.imwrite(os.path.join(a.out, "dbg.png"), dbg)
            if li % 10 == 0: print(f"  layout {li}: {len(rows)} rows", flush=True)
    finally:
        for o in actors:
            if o.type_id.startswith("sensor"):
                try: o.stop()
                except RuntimeError: pass
        world.apply_settings(st0)
        for o in actors[::-1]:
            try: o.destroy()
            except RuntimeError: pass
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "objects.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows → {a.out}/objects.csv")


if __name__ == "__main__":
    main()
