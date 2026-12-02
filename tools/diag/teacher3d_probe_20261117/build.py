# 수정(2026-11-17): 교사 캐시 토큰 3D 정보 탐침 — 표본 선택·목표(GT 박스/LiDAR/레이더 격자)·특징(교사 캐시 7 폴더 풀링) 추출.
#   CPU 전용, 기존 데이터 읽기만. 출력 = results/diag_teacher3d_probe_20261117/{train,val}.npz, pca_ctx.npy
#   사용: CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python tools/diag/teacher3d_probe_20261117/build.py --n_train 4000 --n_val 1500 --workers 12
import argparse, json, os, pickle, sys, time
import numpy as np

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
CACHE = f"{ROOT}/data/nuscenes/laq_cache"
OUT = f"{ROOT}/results/diag_teacher3d_probe_20261117"
sys.path.insert(0, f"{ROOT}/tools/vla_teacher"); sys.path.insert(0, f"{ROOT}/tools")
G, R = 32, 51.2
CELL = 2 * R / G
CLASSES = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
SECT = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]
N_AZ, K_NN = 72, 5
PCA_D = 32


def load_infos(split):
    d = pickle.load(open(f"{ROOT}/data/infos/nuscenes_fusion_infos_{split}.pkl", "rb"))
    return d["infos"]


def cell_idx(x, y):
    c = np.floor((x + R) / CELL).astype(int); r = np.floor((y + R) / CELL).astype(int)
    ok = (c >= 0) & (c < G) & (r >= 0) & (r < G)
    return r, c, ok


def footprint_pts(x, y, l, w, yaw, step=0.25):
    a = np.arange(-l / 2, l / 2 + 1e-6, step) if l > step else np.array([0.0])
    b = np.arange(-w / 2, w / 2 + 1e-6, step) if w > step else np.array([0.0])
    A, B = np.meshgrid(a, b); A, B = A.ravel(), B.ravel()
    c, s = np.cos(yaw), np.sin(yaw)
    return x + c * A - s * B, y + s * A + c * B


def raster_boxes(boxes, vels=None, scores=None):
    """boxes (n,7) x,y,z,l,w,h,yaw (lidar). 반환 occ(G*G) (score 면 셀별 최대 점수), vel (G*G,2) NaN=없음."""
    occ = np.zeros(G * G); vs = np.zeros((G * G, 2)); vn = np.zeros(G * G)
    for i, b in enumerate(boxes):
        px, py = footprint_pts(b[0], b[1], max(b[3], 0.1), max(b[4], 0.1), b[6])
        r, c, ok = cell_idx(px, py)
        k = np.unique(r[ok] * G + c[ok])
        sc = 1.0 if scores is None else scores[i]
        occ[k] = np.maximum(occ[k], sc)
        if vels is not None and np.all(np.isfinite(vels[i])):
            vs[k] += vels[i]; vn[k] += 1
    vel = np.full((G * G, 2), np.nan)
    m = vn > 0
    vel[m] = vs[m] / vn[m, None]
    return occ, vel


def gt_valid(info):
    names = np.asarray(info["gt_names"]); b = np.asarray(info["gt_boxes"], np.float64)
    m = np.isin(names, CLASSES) & (np.asarray(info["num_lidar_pts"]) > 0)
    return m & (np.abs(b[:, 0]) < R) & (np.abs(b[:, 1]) < R)


def lidar_targets(info):
    p = np.fromfile(f"{ROOT}/{info['lidar_path']}", dtype=np.float32).reshape(-1, 5)[:, :3].astype(np.float64)
    ego = (np.abs(p[:, 0]) < 1.2) & (np.abs(p[:, 1]) < 2.8)
    ng = (p[:, 2] > -1.4) & (p[:, 2] < 1.0) & ~ego
    q = p[ng]
    r, c, ok = cell_idx(q[:, 0], q[:, 1])
    cnt = np.bincount(r[ok] * G + c[ok], minlength=G * G)
    occ = (cnt >= 3).astype(np.float32)
    rng = np.hypot(q[:, 0], q[:, 1]); az = (np.degrees(np.arctan2(q[:, 0], q[:, 1])) % 360) // (360 / N_AZ)
    az = az.astype(int)
    rmin = np.full(N_AZ, R)
    np.minimum.at(rmin, az, np.minimum(rng, R))
    return occ, np.log(np.maximum(rmin, 1.0)).astype(np.float32)


def radar_targets(info):
    from nuscenes.utils.data_classes import RadarPointCloud
    P, V = [], []
    for name, lst in info["radars"].items():
        s = lst[0]
        pc = RadarPointCloud.from_file(f"{ROOT}/{s['data_path']}").points  # (18,n) 기본 필터
        Rm, t = np.asarray(s["sensor2lidar_rotation"]), np.asarray(s["sensor2lidar_translation"])
        P.append(pc[:3].T @ Rm.T + t)
        v = np.stack([pc[8], pc[9], np.zeros(pc.shape[1])], 1)          # vx_comp, vy_comp (센서 프레임, 지면 기준)
        V.append(v @ Rm.T)
    P, V = np.concatenate(P), np.concatenate(V)[:, :2]
    r, c, ok = cell_idx(P[:, 0], P[:, 1])
    k = r[ok] * G + c[ok]; P, V = P[ok], V[ok]
    d = np.maximum(np.hypot(P[:, 0], P[:, 1]), 1e-3)
    vr = (V[:, 0] * P[:, 0] + V[:, 1] * P[:, 1]) / d
    sp = np.hypot(V[:, 0], V[:, 1])
    n = np.bincount(k, minlength=G * G).astype(np.float64)
    occ = (n > 0).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        mvr = np.bincount(k, vr, G * G) / n
        msp = np.bincount(k, sp, G * G) / n
    return occ, mvr.astype(np.float32), msp.astype(np.float32), len(k)


def knn_targets(info):
    m = gt_valid(info)
    b = np.asarray(info["gt_boxes"], np.float64)[m]; v = np.asarray(info["gt_velocity"], np.float64)[m]
    d = np.hypot(b[:, 0], b[:, 1]); o = np.argsort(d)[:K_NN]
    T = np.full((K_NN, 4), np.nan)
    T[:len(o), :2] = b[o, :2]; T[:len(o), 2:] = v[o]
    return T.astype(np.float32)


def parse_teacher(text):
    import common_v2 as C2
    p = C2.parse_answer(text)
    objs = p["objects"] if isinstance(p, dict) and "objects" in p else p[0]
    return p, objs


def teacher_obj_array(objs):
    """8 칸 × (present, x, y, l, w, vx, vy, speed) — vx,vy = 1 s 누적 변위(없으면 섹터·속력)."""
    A = np.zeros((8, 8), np.float32)
    for i, o in enumerate(objs[:8]):
        vx = vy = 0.0
        if o.get("fut") and o["fut"][0] is not None:
            vx, vy = o["fut"][0]
        elif o.get("motion") == "moving" and o.get("speed") is not None:
            a = np.radians(45 * SECT.index(o["vel_sector"])); vx, vy = o["speed"] * np.sin(a), o["speed"] * np.cos(a)
        A[i] = [1, o["lat"], o["lon"], o["length"], o["width"], vx, vy, o.get("speed") or 0.0]
    return A


def heading_yaw(o, sector_key="heading"):
    h = o.get(sector_key)
    if h is None:
        return 0.0
    bear = np.radians(45 * SECT.index(h))          # 0 = 전방(+y), 시계방향
    return np.arctan2(np.cos(bear), np.sin(bear))   # 방향벡터 (sin b, cos b) 의 +x 기준 각


def work(args):
    split, info, gen_text, Wpca, mu = args
    import torch
    tok = info["token"]
    out = {}
    H = torch.load(f"{CACHE}/context/{tok}.pt", map_location="cpu", weights_only=True)["hidden"].float().numpy()
    img, txt = H[:1080], H[1080:]
    out["ctx_img_pca"] = ((img - mu) @ Wpca).astype(np.float16)                 # (1080, 32)
    out["ctx_cam"] = img.reshape(6, 180, -1).mean(1).astype(np.float16)          # (6, 1536)
    out["ctx_txt"] = txt.mean(0).astype(np.float16); out["ctx_last"] = txt[-1].astype(np.float16)
    det = torch.load(f"{CACHE}/detection/{tok}.pt", map_location="cpu", weights_only=True)["hidden"].float().numpy().reshape(8, 21, -1)
    fields = [(0, 1), (1, 2), (2, 7), (7, 12), (12, 16), (16, 20), (20, 21)]     # CLS SEC x y l w HEAD
    out["det_f"] = np.stack([det[:, a:b].mean(1) for a, b in fields], 1).astype(np.float16)  # (8,7,1536)
    trk = torch.load(f"{CACHE}/tracking/{tok}.pt", map_location="cpu", weights_only=True)["hidden"].float().numpy().reshape(8, 5, -1)
    out["trk"] = trk.mean(1).astype(np.float16)                                   # (8,1536)
    mot = torch.load(f"{CACHE}/motion/{tok}.pt", map_location="cpu", weights_only=True)["hidden"].float().numpy().reshape(8, 3, 10, -1)
    out["mot"] = mot.mean(2).astype(np.float16)                                   # (8,3,1536)
    pl = torch.load(f"{CACHE}/plan/{tok}.pt", map_location="cpu", weights_only=True)["hidden"].float().numpy()
    out["plan"] = np.concatenate([pl[:8], pl[8:].mean(0, keepdims=True)]).astype(np.float16)  # (9,1536)
    out["map"] = torch.load(f"{CACHE}/map/{tok}.pt", map_location="cpu", weights_only=True)["hidden"].float().numpy().mean(0).astype(np.float16)
    out["act"] = torch.load(f"{CACHE}/action/{tok}.pt", map_location="cpu", weights_only=True)["hidden"].float().numpy().mean(0).astype(np.float16)
    # 목표
    m = gt_valid(info)
    b = np.asarray(info["gt_boxes"], np.float64)[m]; v = np.asarray(info["gt_velocity"], np.float64)[m]
    occ, vel = raster_boxes(b, v)
    out["y_occ_box"] = occ.astype(np.float32); out["y_vel_box"] = vel.astype(np.float32)
    out["y_occ_lidar"], out["y_az_logr"] = lidar_targets(info)
    out["y_occ_radar"], out["y_radar_vr"], out["y_radar_sp"], out["n_radar"] = radar_targets(info)
    out["y_knn"] = knn_targets(info)
    out["ego"] = np.concatenate([np.asarray(info["ego_status"], np.float32), np.asarray(info["gt_ego_fut_cmd"], np.float32)])
    # 교사 생성 문장(파싱) → 객체 배열 + 래스터(문장만으로 얻을 수 있는 정보)
    _, objs = parse_teacher(gen_text)
    A = teacher_obj_array(objs)
    out["txt_obj"] = A
    tb = np.array([[o["lat"], o["lon"], 0, max(o["length"], 0.1), max(o["width"], 0.1), 1, heading_yaw(o)] for o in objs]).reshape(-1, 7)
    to, tv = raster_boxes(tb, A[:len(objs), 5:7].astype(np.float64))
    out["txt_occ"] = to.astype(np.float32); out["txt_vel"] = np.nan_to_num(tv).astype(np.float32)
    out["token"] = tok; out["scene"] = info["scene_token"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=4000)
    ap.add_argument("--n_val", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    gen = {}
    for t in "AB":
        for l in open(f"{CACHE}/_index/teacher_{t}.jsonl"):
            e = json.loads(l); gen[e["token"]] = (e["gen_text"], e["part"])
    rng = np.random.default_rng(a.seed)
    sel = {}
    for split, n in (("train", a.n_train), ("val", a.n_val)):
        inf = [i for i in load_infos(split) if i["token"] in gen]
        assert all(gen[i["token"]][1].startswith(split) for i in inf)
        idx = np.sort(rng.choice(len(inf), n, replace=False))
        sel[split] = [inf[i] for i in idx]
        print(split, "pool", len(inf), "chosen", n, flush=True)
    import torch
    torch.set_num_threads(4)
    # 문맥 영상 토큰 PCA(train 표본 150 개로만 적합)
    X = np.concatenate([torch.load(f"{CACHE}/context/{i['token']}.pt", weights_only=True)["hidden"][:1080].float().numpy()
                        for i in sel["train"][:: max(1, a.n_train // 150)][:150]])
    mu = X.mean(0); C = np.cov((X - mu).T)
    w, U = np.linalg.eigh(C); Wpca = U[:, ::-1][:, :PCA_D].astype(np.float32)
    print("ctx PCA var explained", float(w[::-1][:PCA_D].sum() / w.sum()), flush=True)
    np.save(f"{OUT}/pca_ctx.npy", np.concatenate([mu[None], Wpca.T]))
    del X
    from multiprocessing import Pool
    for split in ("train", "val"):
        t0 = time.time()
        jobs = [(split, i, gen[i["token"]][0], Wpca, mu.astype(np.float32)) for i in sel[split]]
        with Pool(a.workers, initializer=lambda: torch.set_num_threads(1)) as pool:
            res = pool.map(work, jobs, chunksize=8)
        keys = res[0].keys()
        np.savez(f"{OUT}/{split}.npz", **{k: np.stack([r[k] for r in res]) for k in keys})
        print(split, "done", len(res), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
