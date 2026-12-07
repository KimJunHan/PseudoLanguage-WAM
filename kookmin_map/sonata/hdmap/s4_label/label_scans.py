"""4단계 3D auto labeling (1차: 기하·intensity 기반).  스캔 단위로
  - Patchwork++ 로 지면/비지면 분리
  - 지면 점 중 intensity 가 거리별 노면 중앙값보다 크게 높은 점 → 노면표시(marking)
  - 비지면 점은 지면 높이 기준 상대 높이로 low(연석·턱 0.05~0.5 m) / object(그 외) (PTv3 등 semantic seg 로 대체 예정)
를 라벨하고, georef 궤적(traj_5186.tum)으로 deskew·누적한 뒤 voxel 다수결로 라벨 점군(LAS, classification)을 만든다.
  sonata/slam/.venv/bin/python label_scans.py TRAJ_5186.tum SCANS_DIR OUT_DIR [--every 2] [--voxel 0.05] [--t0 --t1] [--levels levels.json --level surface|underground|all]
classification: 1 ground, 2 marking, 3 low(curb), 4 object, 5 high(>3 m: 수목·건물 상부)"""
import sys, os, glob, argparse, json, numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
import pypatchworkpp as pw, laspy
X_OFF, Y_OFF = 199000.0, 556000.0
ap = argparse.ArgumentParser(); ap.add_argument("traj"); ap.add_argument("scans"); ap.add_argument("out")
ap.add_argument("--every", type=int, default=2); ap.add_argument("--voxel", type=float, default=0.05)
ap.add_argument("--rmin", type=float, default=2.5); ap.add_argument("--rmax", type=float, default=50.0)
ap.add_argument("--t0", type=float); ap.add_argument("--t1", type=float); ap.add_argument("--sensor_height", type=float, default=1.70)
ap.add_argument("--mark_k", type=float, default=3.0); ap.add_argument("--mark_min", type=float, default=12.0)
ap.add_argument("--levels", help="levels.json (underground 구간 목록)"); ap.add_argument("--level", default="surface", choices=["surface", "underground", "all"], help="surface = 지하 구간 스캔 제외, underground = 지하 구간만")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
est = np.loadtxt(a.traj); tt = est[:, 0]; pw_ = est[:, 1:4]; slerp = Slerp(tt, Rot.from_quat(est[:, 4:8]))
def pose(ts):
    ts = np.clip(ts, tt[0], tt[-1]); return np.c_[[np.interp(ts, tt, pw_[:, k]) for k in range(3)]].T, slerp(ts)
prm = pw.Parameters(); prm.sensor_height = a.sensor_height; prm.min_range = a.rmin; prm.max_range = a.rmax; prm.verbose = False
seg = pw.patchworkpp(prm)
fs = sorted(glob.glob(f"{a.scans}/*.npy")); ts_all = np.array([int(os.path.basename(f)[:-4]) for f in fs]) * 1e-9
t0 = tt[0] if a.t0 is None else a.t0; t1 = tt[-1] if a.t1 is None else a.t1
keep = (ts_all >= t0) & (ts_all <= t1)
if a.levels and a.level != "all":
    import json as _json; ug = np.zeros_like(keep)
    for u0, u1 in _json.load(open(a.levels))["underground"]: ug |= (ts_all >= u0) & (ts_all <= u1)
    keep &= ug if a.level == "underground" else ~ug
sel = np.nonzero(keep)[0][::a.every]; print(f"스캔 {len(sel)} 개, every {a.every}, level {a.level}", flush=True)
def vox_key(P):
    key = np.floor(P / a.voxel).astype(np.int64); return (key[:, 0] * 73856093) ^ (key[:, 1] * 19349663) ^ (key[:, 2] * 83492791)
def reduce_block(kk, P, I, C):
    """voxel 키별 (클래스 카운트 6, 좌표합 3, intensity 합) 집계"""
    uk, inv = np.unique(kk, return_inverse=True); nv = len(uk)
    cnt = np.zeros((nv, 6), np.int64); np.add.at(cnt, (inv, C.astype(int)), 1)
    sP = np.zeros((nv, 3)); np.add.at(sP, inv, P); sI = np.zeros(nv); np.add.at(sI, inv, I); return uk, cnt, sP, sI
acc = None; P_all, I_all, C_all = [], [], []; BLOCK = 400
def flush():
    global acc, P_all, I_all, C_all
    if not P_all: return
    P = np.concatenate(P_all); I = np.concatenate(I_all); C = np.concatenate(C_all); P_all, I_all, C_all = [], [], []
    blk = reduce_block(vox_key(P), P, I, C)
    if acc is None: acc = blk; return
    uk = np.concatenate([acc[0], blk[0]]); cnt = np.concatenate([acc[1], blk[1]]); sP = np.concatenate([acc[2], blk[2]]); sI = np.concatenate([acc[3], blk[3]])
    u, inv = np.unique(uk, return_inverse=True); c2 = np.zeros((len(u), 6), np.int64); np.add.at(c2, inv, cnt); p2 = np.zeros((len(u), 3)); np.add.at(p2, inv, sP); i2 = np.zeros(len(u)); np.add.at(i2, inv, sI)
    acc = (u, c2, p2, i2)
for n, i in enumerate(sel):
    pts = np.load(fs[i]).astype(np.float64); r = np.linalg.norm(pts[:, :3], axis=1); pts = pts[(r > a.rmin) & (r < a.rmax)]; r = r[(r > a.rmin) & (r < a.rmax)]
    if len(pts) < 100: continue
    seg.estimateGround(pts[:, :4]); gi = seg.getGroundIndices(); ng = seg.getNongroundIndices()
    cls = np.full(len(pts), 4, np.uint8); cls[gi] = 1
    # 노면표시: 지면 점 intensity 를 2 m 거리 구간별 중앙값·MAD 와 비교
    if len(gi) > 50:
        rb = np.floor(r[gi] / 2.0).astype(int); I = pts[gi, 3]
        med = np.zeros(rb.max() + 1); mad = np.zeros(rb.max() + 1)
        for b in np.unique(rb):
            v = I[rb == b]; med[b] = np.median(v); mad[b] = np.median(np.abs(v - med[b])) + 1e-3
        mark = I > med[rb] + np.maximum(a.mark_k * 1.4826 * mad[rb], a.mark_min)
        cls[np.asarray(gi)[mark]] = 2
    # 비지면: 주변 지면 높이(근처 지면 점 z 의 2 m 격자 최소) 기준 상대 높이
    if len(gi) > 50 and len(ng) > 0:
        gxy = np.floor(pts[gi, :2] / 2.0).astype(np.int64); gz = pts[gi, 2]
        key = gxy[:, 0] * 100003 + gxy[:, 1]; order = np.argsort(key); ks, zs = key[order], gz[order]
        uk, first = np.unique(ks, return_index=True); zmin = np.minimum.reduceat(zs, first)
        nxy = np.floor(pts[ng, :2] / 2.0).astype(np.int64); nk = nxy[:, 0] * 100003 + nxy[:, 1]
        idx = np.searchsorted(uk, nk); idx = np.clip(idx, 0, len(uk) - 1); has = uk[idx] == nk
        h = pts[ng, 2] - np.where(has, zmin[idx], -a.sensor_height)
        c = np.where(h < 0.5, 3, np.where(h > 3.0, 5, 4)); cls[np.asarray(ng)] = c
    tp = ts_all[i] + pts[:, 4]; edges = np.linspace(tp.min(), tp.max() + 1e-6, 9); b = np.clip(np.searchsorted(edges, tp, side="right") - 1, 0, 7)
    pc, rc = pose(0.5 * (edges[:-1] + edges[1:])); out = np.empty((len(pts), 3))
    for k in range(8):
        m = b == k; out[m] = rc[k].apply(pts[m, :3]) + pc[k]
    P_all.append(out); I_all.append(pts[:, 3]); C_all.append(cls)
    if len(P_all) >= BLOCK: flush(); print(f"  {n+1}/{len(sel)} voxel {len(acc[0]):,}", flush=True)
flush()
uk, counts, sP, sI = acc; nv = len(uk); cls_v = counts.argmax(1).astype(np.uint8); n_v = counts.sum(1); Pv = sP / n_v[:, None]; Iv = sI / n_v
h = laspy.LasHeader(point_format=1, version="1.4"); h.offsets = [X_OFF, Y_OFF, 0.0]; h.scales = [0.001, 0.001, 0.001]
las = laspy.LasData(h); las.x = Pv[:, 0] + X_OFF; las.y = Pv[:, 1] + Y_OFF; las.z = Pv[:, 2]
las.intensity = np.clip(Iv, 0, 65535).astype(np.uint16); las.classification = cls_v; las.point_source_id = np.clip(n_v, 0, 65535).astype(np.uint16)
las.write(f"{a.out}/labeled_5186.las")
names = {1: "ground", 2: "marking", 3: "low", 4: "object", 5: "high"}; st = {names[k]: int((cls_v == k).sum()) for k in names}
json.dump(st, open(f"{a.out}/label_stats.json", "w"), indent=1); print("voxel", nv, st)
