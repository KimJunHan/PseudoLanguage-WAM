"""문제 2 근거 실험: 학습되지 않은 클래스(미라벨 객체)에 대한 카메라 3D 인식 성능과 LiDAR 자동 라벨 품질.

    python scripts/problem2_probe.py --out logs/p2_probe.csv
    python scripts/problem2_probe.py --summary logs/p2_probe.csv

시나리오: Town05, ego 정지(B2D 6-카메라 rig + B2D 위치 semantic LiDAR + 전방 instance-seg 카메라),
전방 차선에 객체 1개씩 8~40 m, yaw 0°/60° 로 배치. 객체: CARLA 정적 prop(학습 클래스 아님) + 참조 차량(car).
프레임마다 기록:
  (1) HiP-AD (S1): 클래스 무관 매칭(BEV 중심거리 < 1.5+0.05Z) → 검출 여부/점수/클래스, 거리·크기·yaw 오차
  (2) LiDAR 자동 라벨 (클래스 무관): 지면 위 점 → 0.3 m 격자 연결요소 → GT 와 가장 가까운 군집 → minAreaRect 박스.
      (oracle: semantic LiDAR 의 object idx 로 고른 점으로 같은 박스 피팅 = 군집화 오류 제외 상한)
  (3) 단안 기하 거리: instance mask 하단 접지점-도로평면 교차(클래스 무관) vs 크기 prior(차 높이 1.5 m 가정) 거리.
"""
import argparse
import csv
import math
import os
import queue
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import calib  # noqa: E402
from sweep import get_frame, lidar_to_front_depth  # noqa: E402

OBJECTS = [  # (blueprint, 표시 이름, 비유)
    ("vehicle.tesla.model3", "car (seen)", "reference"),
    ("static.prop.haybalelb", "hay bale", "farm object"),
    ("static.prop.container", "dumpster", "unseen box-like"),
    ("static.prop.doghouse", "dog house", "small animal-size"),
    ("static.prop.vendingmachine", "vending machine", "unseen tall"),
    ("static.prop.kiosk_01", "kiosk", "unseen large"),
    ("static.prop.foodcart", "food cart", "unseen large (machinery-like)"),
    ("static.prop.busstop", "bus stop", "unseen wide"),
]
OBJECTS_CAMPUS = [  # 국민대 캠퍼스에 실제로 나오는 미학습 물체 (코끼리·농기계 대신)
    ("vehicle.tesla.model3", "car (seen)", "reference"),
    ("static.prop.trafficwarning", "warning trailer", "construction machinery-like"),
    ("static.prop.foodcart", "food cart", "campus vendor / machinery-like"),
    ("static.prop.shoppingcart", "hand cart", "campus delivery cart"),
    ("static.prop.box03", "fallen box", "road debris"),
    ("static.prop.trashcan05", "trash bin", "rolled-out bin"),
    ("static.prop.plastictable", "plastic table", "festival furniture"),
    ("static.prop.haybalelb", "hay bale", "farm object"),
]
DISTS = [8, 12, 16, 20, 25, 30, 35, 40]
YAWS = [0, 60]
H_PRIOR = 1.5           # 크기 prior: 승용차 높이 [m]
LIDAR_POS = (-0.39, 0.0, 1.84)   # B2D LIDAR_TOP (ego 기준, CARLA 좌표)


def yaw_err(a, b, period=math.pi):
    d = (a - b) % period
    return min(d, period - d)


def fit_box(P, ground_z):
    """xy 점 → minAreaRect. 반환 (cx, cy, l, w, yaw[rad, 긴 변 방향], h)."""
    import cv2
    rect = cv2.minAreaRect(P[:, :2].astype(np.float32))
    (cx, cy), (a, b), ang = rect
    yaw = math.radians(ang)
    if b > a:
        a, b, yaw = b, a, yaw + math.pi / 2
    return cx, cy, a, b, yaw, float(P[:, 2].max() - ground_z)


def cluster_nearest(P, ground_z, gt_xy, cell=0.3):
    """지면(+0.25 m) 위 점의 격자 연결요소 군집 중 GT 중심에 가장 가까운 것 (클래스 무관 proposal)."""
    from scipy import ndimage
    Q = P[(P[:, 2] > ground_z + 0.25) & (np.hypot(P[:, 0] - gt_xy[0], P[:, 1] - gt_xy[1]) < 15)]
    if len(Q) < 3:
        return None
    ij = np.floor((Q[:, :2] - Q[:, :2].min(0)) / cell).astype(int)
    grid = np.zeros(ij.max(0) + 1, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3)))
    pl = lab[ij[:, 0], ij[:, 1]]
    best, bd = None, 1e9
    for k in range(1, n + 1):
        C = Q[pl == k]
        if len(C) < 3:
            continue
        d = np.hypot(*(C[:, :2].mean(0) - gt_xy))
        if d < bd:
            best, bd = C, d
    return best if bd < 3.0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "localhost"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 2000)))
    ap.add_argument("--town", default="Town05", help="빈 문자열이면 현재 월드(국민대: scripts/load_kookmin_world.py)")
    ap.add_argument("--rig", default="b2d", help="b2d | sonata (실차 DN8 리그, 맞는 calib 사용)")
    ap.add_argument("--site", default="", help="국민대 직선 구간: flat0, up0, garage1 … (scripts/p1_kookmin.find_sites)")
    ap.add_argument("--objset", default="default", help="default | campus")
    ap.add_argument("--spawn", type=int, default=0)
    ap.add_argument("--warm", type=int, default=6)
    ap.add_argument("--meas", type=int, default=3)
    ap.add_argument("--out", default="logs/p2_probe.csv")
    a = ap.parse_args()

    import carla
    from hipad_runner import LITE_PRESETS, HipadRunner
    runner = HipadRunner(device="cuda:0", **LITE_PRESETS["S1"])

    client = carla.Client(a.host, a.port)
    client.set_timeout(60.0)
    world = client.load_world(a.town) if a.town else client.get_world()
    from p1_kookmin import RIGS, along, find_sites
    rig = RIGS[a.rig](); objects = OBJECTS_CAMPUS if a.objset == "campus" else OBJECTS
    st = world.get_settings()
    st.synchronous_mode, st.fixed_delta_seconds = True, 1.0 / 20
    world.apply_settings(st)
    bl = world.get_blueprint_library()
    cmap = world.get_map()
    sp = cmap.get_spawn_points()[a.spawn]; wp_site = None
    if a.site:
        cls, k = a.site.rstrip("0123456789"), int(a.site[len(a.site.rstrip("0123456789")):] or 0)
        g, wp_site = find_sites(world, k + 1)[cls][k]; sp = wp_site.transform; sp.location.z += 0.05
        print(f"site {a.site}: grade {g * 100:+.1f} % at ({sp.location.x:.0f}, {sp.location.y:.0f}, {sp.location.z:.1f})", flush=True)
    actors, rows = [], []
    try:
        ego = world.spawn_actor(bl.find("vehicle.lincoln.mkz_2020"), sp)
        ego.set_simulate_physics(False)
        actors.append(ego)
        qs = {}

        def attach(bp, tf, name):
            s = world.spawn_actor(bp, tf, attach_to=ego)
            q = queue.Queue()
            s.listen(q.put)
            qs[name] = q
            actors.append(s)
            return s

        for n, c in rig.items():
            b = bl.find("sensor.camera.rgb")
            b.set_attribute("image_size_x", str(calib.IMG_W))
            b.set_attribute("image_size_y", str(calib.IMG_H))
            b.set_attribute("fov", str(c["fov"]))
            attach(b, carla.Transform(carla.Location(c["x"], c["y"], c["z"]),
                                      carla.Rotation(pitch=c["pitch"], yaw=c["yaw"])), n)
        cf = rig["CAM_FRONT"]
        b = bl.find("sensor.camera.instance_segmentation")
        b.set_attribute("image_size_x", str(calib.IMG_W))
        b.set_attribute("image_size_y", str(calib.IMG_H))
        b.set_attribute("fov", str(cf["fov"]))
        inst_cam = attach(b, carla.Transform(carla.Location(cf["x"], cf["y"], cf["z"]),
                                             carla.Rotation(pitch=cf["pitch"], yaw=cf["yaw"])), "INST")
        b = bl.find("sensor.lidar.ray_cast_semantic")
        if a.rig == "sonata":   # VLP-32C: 32 ch, +15 ~ −25°, 회전당 점 수를 실차(10 Hz 에 60k)와 같게 → 20 Hz 틱에서 1.2M pts/s
            lcfg, lpos = dict(channels=32, range=100, points_per_second=1200000, rotation_frequency=20, upper_fov=15, lower_fov=-25), (1.285 - 1.42, 0.0, 1.70)
        else:
            lcfg, lpos = dict(channels=64, range=85, points_per_second=1300000, rotation_frequency=20, upper_fov=10, lower_fov=-30), LIDAR_POS
        for k, v in lcfg.items():
            b.set_attribute(k, str(v))
        lidar = attach(b, carla.Transform(carla.Location(*lpos)), "LIDAR")

        objs = []
        for bp_id, name, role in objects:
            o = world.spawn_actor(bl.find(bp_id), carla.Transform(sp.location + carla.Location(z=-60 - 10 * len(objs))))
            if bp_id.startswith("vehicle"):
                o.set_simulate_physics(False)
            objs.append((o, name, role))
            actors.append(o)

        cb = calib.build(rig)
        wp0 = wp_site or cmap.get_waypoint(sp.location)
        cam_x = cf["x"]
        f_px = calib.IMG_W / (2 * math.tan(math.radians(cf["fov"]) / 2))
        step = 0
        park = lambda o, k: o.set_transform(carla.Transform(sp.location + carla.Location(z=-60 - 10 * k)))  # noqa: E731

        for k, (obj, name, role) in enumerate(objs):
            for yaw_off in YAWS:
                for d in DISTS:
                    wp = along(cmap, wp0, d + cam_x) if wp_site else wp0.next(d + cam_x)[0]
                    if wp is None:
                        continue
                    tf = wp.transform
                    tf.location.z = wp.transform.location.z + 0.02
                    tf.rotation.yaw += yaw_off
                    obj.set_transform(tf)
                    step += 40                                   # 배치마다 temporal 메모리 분리 (>2 s)
                    for i in range(a.warm + a.meas):
                        frame = world.tick()
                        step += 1
                        data = {n: get_frame(q, frame) for n, q in qs.items() if n in calib.CAMERA}
                        inst = qs["INST"].get(timeout=10.0)
                        while inst.frame < frame:
                            inst = qs["INST"].get(timeout=10.0)
                        lid = qs["LIDAR"].get(timeout=10.0)
                        while lid.frame < frame:
                            lid = qs["LIDAR"].get(timeout=10.0)
                        out = runner.infer(data, cb, step, score_thr=0.05)
                        if i < a.warm:
                            continue
                        rows.append(measure(world, ego, obj, name, role, d, yaw_off, out, inst, lid, inst_cam,
                                            lidar, cam_x, f_px, wp.transform.location.z))
                    park(obj, k)
                print(f"  {name:16s} yaw {yaw_off:2d}: done ({len(rows)} rows)", flush=True)
            park(obj, k)
    finally:
        st.synchronous_mode = False
        world.apply_settings(st)
        for x in actors[::-1]:
            try:
                if x.type_id.startswith("sensor"):
                    x.stop()
                x.destroy()
            except RuntimeError:
                pass

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    summarize(a.out)


def measure(world, ego, obj, name, role, d, yaw_off, out, inst, lid, inst_cam, lidar, cam_x, f_px, ground_z):
    import carla  # noqa: F401
    T = np.array(ego.get_transform().get_matrix())
    bb = obj.bounding_box
    otf = obj.get_transform()
    verts = np.array([[v.x, v.y, v.z] for v in bb.get_world_vertices(otf)])
    c_w = verts.mean(0)
    gt_l, gt_w, gt_h = 2 * bb.extent.x, 2 * bb.extent.y, verts[:, 2].max() - ground_z
    gt_yaw_w = math.radians(otf.rotation.yaw + bb.rotation.yaw)
    gt_lid = calib.carla_to_lidar(T, [c_w])[0]
    gz, _ = lidar_to_front_depth(gt_lid, cam_x)
    vl = calib.carla_to_lidar(T, verts)
    front_z = float(np.min(vl[:, 1]) - (cam_x - 0.0)) if False else float(min(lidar_to_front_depth(p, cam_x)[0] for p in vl))
    row = dict(obj=name, role=role, dist=d, yaw_off=yaw_off, gt_depth=gz, gt_front=front_z,
               gt_l=gt_l, gt_w=gt_w, gt_h=gt_h)

    # (1) HiP-AD — 클래스 무관 매칭
    B = out["boxes"]
    if len(B):
        dd = np.hypot(B[:, 0] - gt_lid[0], B[:, 1] - gt_lid[1])
        cand = np.where(dd < 1.5 + 0.05 * gz)[0]
        if len(cand):
            j = cand[np.argmax(out["scores"][cand])]
            b = B[j]
            hd = b[6]                                                # heading (lidar), remap_box 규약
            gt_hd_lid = math.atan2(*(calib.carla_to_lidar(T, [c_w + [math.cos(gt_yaw_w), math.sin(gt_yaw_w), 0]])[0][:2]
                                     - gt_lid[:2])[::-1])
            row.update(hip_score=float(out["scores"][j]), hip_cls=out["names"][j],
                       hip_depth=lidar_to_front_depth(b, cam_x)[0], hip_bev_err=float(dd[j]),
                       hip_l=float(b[3]), hip_w=float(b[4]), hip_h=float(b[5]),
                       hip_yaw_err=math.degrees(yaw_err(hd, gt_hd_lid)))

    # (2) LiDAR 자동 라벨 (world 좌표로)
    raw = np.frombuffer(lid.raw_data, dtype=np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"),
                                                     ("cos", "f4"), ("idx", "u4"), ("tag", "u4")]))
    P = np.c_[raw["x"], raw["y"], raw["z"]].astype(np.float64)
    Tl = np.array(lidar.get_transform().get_matrix())
    Pw = (Tl @ np.c_[P, np.ones(len(P))].T).T[:, :3]
    for tag, sel in (("lid", cluster_nearest(Pw, ground_z, c_w[:2])),
                     ("lido", Pw[(raw["idx"] == obj.id)] if (raw["idx"] == obj.id).sum() >= 3 else None)):
        if sel is None or len(sel) < 3:
            row[f"{tag}_n"] = 0 if sel is None else len(sel)
            continue
        cx, cy, l_, w_, yw, h_ = fit_box(sel, ground_z)
        row.update({f"{tag}_n": len(sel), f"{tag}_bev_err": float(np.hypot(cx - c_w[0], cy - c_w[1])),
                    f"{tag}_l": l_, f"{tag}_w": w_, f"{tag}_h": h_,
                    f"{tag}_yaw_err": math.degrees(yaw_err(yw, gt_yaw_w if gt_l >= gt_w else gt_yaw_w + math.pi / 2))})

    # (3) 단안 기하 거리 — instance mask
    im = np.frombuffer(inst.raw_data, np.uint8).reshape(inst.height, inst.width, 4)
    ids = im[:, :, 1].astype(np.int32) + (im[:, :, 0].astype(np.int32) << 8)      # G + B<<8
    Tc_inv = np.array(inst_cam.get_transform().get_inverse_matrix())
    c = (Tc_inv @ np.c_[verts, np.ones(8)].T).T
    if (c[:, 0] > 0.5).all():
        u = f_px * c[:, 1] / c[:, 0] + inst.width / 2
        v = -f_px * c[:, 2] / c[:, 0] + inst.height / 2
        u0, u1 = int(max(0, u.min())), int(min(inst.width - 1, u.max()))
        v0, v1 = int(max(0, v.min())), int(min(inst.height - 1, v.max()))
        if u1 > u0 + 1 and v1 > v0 + 1:
            roi = ids[v0:v1 + 1, u0:u1 + 1]
            mid = obj.id & 0xFFFF
            m_ = roi == mid
            if m_.sum() < 10:                                  # actor id 인코딩이 다르면 상자 중앙 최빈값
                cc = roi[roi.shape[0] // 4: 3 * roi.shape[0] // 4, roi.shape[1] // 4: 3 * roi.shape[1] // 4]
                vals, cnt = np.unique(cc, return_counts=True)
                m_ = roi == vals[np.argmax(cnt)]
            rr, cc_ = np.nonzero(m_)
            if len(rr) >= 10:
                vb = v0 + rr.max() + 0.5
                ub = u0 + cc_[rr == rr.max()].mean()
                h_pix = rr.max() - rr.min() + 1
                # 접지점 광선과 도로평면 z = ground_z 교차 (카메라 world 자세 사용, 지면은 평면 가정)
                Tc = np.array(inst_cam.get_transform().get_matrix())
                ray_c = np.array([1.0, (ub - inst.width / 2) / f_px, -(vb - inst.height / 2) / f_px])
                o_w, r_w = Tc[:3, 3], Tc[:3, :3] @ ray_c
                if r_w[2] < -1e-6:
                    p = o_w + r_w * (ground_z - o_w[2]) / r_w[2]
                    row["geo_front"] = lidar_to_front_depth(calib.carla_to_lidar(T, [p])[0], cam_x)[0]
                # 실제 시스템 가정: 지면 = ego 차체 바닥면(차량 좌표 z = 0) 의 연장 → 경사로에서 어긋남
                Ti = np.linalg.inv(T); o_e = (Ti @ np.r_[o_w, 1])[:3]; r_e = Ti[:3, :3] @ r_w
                if r_e[2] < -1e-6:
                    pe = o_e + r_e * (0.0 - o_e[2]) / r_e[2]; pw = (T @ np.r_[pe, 1])[:3]
                    row["geo_flat_front"] = lidar_to_front_depth(calib.carla_to_lidar(T, [pw])[0], cam_x)[0]
                row["prior_front"] = f_px * H_PRIOR / h_pix
                row["mask_px"] = int(m_.sum())
    return row


def summarize(path):
    import pandas as pd
    d = pd.read_csv(path)
    d["seen"] = d.role == "reference"
    print(f"{'object':16s} {'recall@.3':>9s} {'recall@.1':>9s} {'HiP |dZ|/Z':>10s} {'HiP size err':>12s} "
          f"{'LiDAR bev':>9s} {'LiDAR size':>10s} {'LiDAR yaw':>9s} {'geo |dZ|/Z':>10s} {'prior |dZ|/Z':>12s} {'geoflat':>8s}")
    for n, g in d.groupby("obj", sort=False):
        r3 = (g.hip_score >= 0.3).mean()
        r1 = (g.hip_score >= 0.1).mean()
        h = g[g.hip_score >= 0.3]
        hz = ((h.hip_depth - h.gt_depth).abs() / h.gt_depth).mean() if len(h) else np.nan
        hs = (((h.hip_l / h.gt_l - 1).abs() + (h.hip_w / h.gt_w - 1).abs() + (h.hip_h / h.gt_h - 1).abs()) / 3).mean() if len(h) else np.nan
        L = g[g.lid_n > 0]
        lb = L.lid_bev_err.median()
        ls = (((L.lid_l / L.gt_l.where(L.gt_l >= L.gt_w, L.gt_w) - 1).abs() +
               (L.lid_w / L.gt_w.where(L.gt_l >= L.gt_w, L.gt_l) - 1).abs() + (L.lid_h / L.gt_h - 1).abs()) / 3).median()
        ly = L.lid_yaw_err.median()
        gz = ((g.geo_front - g.gt_front).abs() / g.gt_front).median()
        pz = ((g.prior_front - g.gt_front).abs() / g.gt_front).median()
        gf = ((g.geo_flat_front - g.gt_front).abs() / g.gt_front).median() if "geo_flat_front" in g else np.nan
        print(f"{n:16s} {r3:9.2f} {r1:9.2f} {hz:10.3f} {hs:12.2f} {lb:8.2f}m {ls:10.2f} {ly:8.1f}° {gz:10.3f} {pz:12.3f} {gf:8.3f}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--summary":
        summarize(sys.argv[2])
    else:
        main()
