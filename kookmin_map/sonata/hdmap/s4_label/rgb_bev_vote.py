"""RGB 분할 결과를 BEV 로 투표: 라이다 지면 셀(0.2 m)의 중심을 각 분할 영상에 투영해 road / nonroad / 기타 표를 센다.
  sonata/slam/.venv/bin/python rgb_bev_vote.py labeled.las traj_5186.tum SEG_DIR OUT.npz [--cell 0.2 --rmax 35 --debug N]
  - 영상 시각 = header.stamp − stamp_minus_exposure_ms(calib), 포즈는 GLIM georef 궤적(velodyne) 보간
  - 투영: p_cam = T_cam_lidar · T_velo_w · p_w, cv2.projectPoints(K, plumb_bob dist); 분할 PNG 는 1/2 해상도
  - 가림: 지면 +occ_h(0.5 m) 이상 높은 비지면 복셀(0.25 m) 의 깊이 버퍼(4 px 격자)보다 occ_margin(2 m) 이상 먼 지면 셀은 버림
출력 npz: x0,y0,cell, road(H,W) uint16, nonroad, other, + preview PNG (road 비율)"""
import sys, os, glob, json, argparse, numpy as np, laspy, cv2, yaml
from scipy.spatial.transform import Rotation as Rot, Slerp
ap = argparse.ArgumentParser(); ap.add_argument("las"); ap.add_argument("traj"); ap.add_argument("seg"); ap.add_argument("out")
ap.add_argument("--cell", type=float, default=0.2); ap.add_argument("--rmax", type=float, default=25.0); ap.add_argument("--rmin", type=float, default=2.0); ap.add_argument("--debug", type=int, default=0); ap.add_argument("--occ_h", type=float, default=0.5); ap.add_argument("--occ_margin", type=float, default=2.0)
ap.add_argument("--calib", default="/workspace/sv/sonata/sonata_6cam_calib.yaml"); ap.add_argument("--bag"); a = ap.parse_args()
X_OFF, Y_OFF = 199000.0, 556000.0
meta = json.load(open(f"{a.seg}/seg_meta.json")); road_ids = np.array(meta["road_ids"]); nonroad_ids = np.array(meta["nonroad_ids"]); scale = meta["scale"]; expo = meta["exposure_ms"]
lut = np.zeros(256, np.uint8); lut[road_ids] = 1; lut[nonroad_ids] = 2           # 0 기타, 1 road, 2 nonroad
las = laspy.read(a.las); c = np.asarray(las.classification); gm = (c == 1) | (c == 2)
x, y, z = np.asarray(las.x)[gm], np.asarray(las.y)[gm], np.asarray(las.z)[gm]
x0, y0 = x.min() - 1, y.min() - 1; W, H = int((x.max() - x0) / a.cell) + 2, int((y.max() - y0) / a.cell) + 2
ix = ((x - x0) / a.cell).astype(np.int32); iy = ((y - y0) / a.cell).astype(np.int32)
cnt = np.zeros((H, W), np.float32); zs = np.zeros((H, W), np.float32); np.add.at(cnt, (iy, ix), 1); np.add.at(zs, (iy, ix), z)
has = cnt > 0; zg = zs / np.maximum(cnt, 1)
rr, cc = np.nonzero(has); cx = x0 + (cc + 0.5) * a.cell; cy = y0 + (rr + 0.5) * a.cell; cz = zg[rr, cc]
Pw = np.c_[cx, cy, cz]; print(f"지면 셀 {len(Pw)} ({a.cell} m)", flush=True)
from scipy.spatial import cKDTree
kd = cKDTree(Pw[:, :2])
# 가림 처리용 비지면 복셀(0.25 m): 나무·건물·차량 뒤의 지면 셀 표를 버린다 (경사지에서 수목 뒤 지면이 vegetation 표를 받는 문제)
ng = (c == 3) | (c == 4) | (c == 5); Q = np.c_[np.asarray(las.x)[ng], np.asarray(las.y)[ng], np.asarray(las.z)[ng]]
Q = np.unique(np.floor(Q / 0.25).astype(np.int32), axis=0) * 0.25 + 0.125
qix = np.clip(((Q[:, 0] - x0) / a.cell).astype(int), 0, W - 1); qiy = np.clip(((Q[:, 1] - y0) / a.cell).astype(int), 0, H - 1)
Q = Q[has[qiy, qix] & (Q[:, 2] - zg[qiy, qix] > a.occ_h)]          # 지면보다 occ_h 이상 높은 것만 가림막 (연석·관목 제외)
kdq = cKDTree(Q[:, :2]); print(f"가림막 복셀 {len(Q)} (지면 +{a.occ_h} m 이상)", flush=True)
BIN = 4
T = np.loadtxt(a.traj); tt = T[:, 0]; pw = T[:, 1:4] + [X_OFF, Y_OFF, 0]; slerp = Slerp(tt, Rot.from_quat(T[:, 4:8]))
cal = yaml.safe_load(open(a.calib))["cameras"]
cams = {}
for cn, v in cal.items():
    cams[cn] = dict(T=np.array(v["T_cam_lidar"], float), K=np.array(v["camera_matrix"], float).reshape(3, 3), D=np.array(v["distortion"], float), w=v["image_width"], h=v["image_height"])
votes = np.zeros((3, H, W), np.uint16); n_img = 0; dbg = 0
files = sorted(glob.glob(f"{a.seg}/cam*/*.png"))
for f in files:
    cn = os.path.basename(os.path.dirname(f)); st = int(os.path.basename(f)[:-4]); t = st * 1e-9 - expo[cn] * 1e-3
    if t < tt[0] or t > tt[-1]: continue
    cam = cams[cn]; p = np.array([np.interp(t, tt, pw[:, k]) for k in range(3)]); R = slerp(t).as_matrix()      # world ← velodyne
    T_w_v = np.eye(4); T_w_v[:3, :3] = R; T_w_v[:3, 3] = p; T_c_w = cam["T"] @ np.linalg.inv(T_w_v)
    idx = kd.query_ball_point(p[:2], a.rmax)
    if not idx: continue
    P = Pw[idx]; Pc = (T_c_w[:3, :3] @ P.T).T + T_c_w[:3, 3]
    m = (Pc[:, 2] > a.rmin) & (np.linalg.norm(Pc, axis=1) < a.rmax)
    if not m.any(): continue
    uv, _ = cv2.projectPoints(Pc[m].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam["K"], cam["D"]); uv = uv.reshape(-1, 2) * scale
    seg = cv2.imread(f, cv2.IMREAD_UNCHANGED); hs, ws = seg.shape
    u = np.round(uv[:, 0]).astype(int); v = np.round(uv[:, 1]).astype(int); inb = (u >= 0) & (u < ws) & (v >= 0) & (v < hs)
    # 왜곡 모델 밖(시야각 큰 점이 되돌아오는 현상) 제거: 정규화 좌표 |x/z| < 1.6
    ok = inb & (np.abs(Pc[m][:, 0] / Pc[m][:, 2]) < 1.6) & (np.abs(Pc[m][:, 1] / Pc[m][:, 2]) < 1.2)
    # 깊이 버퍼: 비지면 복셀을 같은 영상에 투영해 BIN 픽셀 격자별 최소 깊이; 지면 셀이 그보다 1 m 이상 멀면 가려진 것
    qi = kdq.query_ball_point(p[:2], a.rmax)
    if qi:
        Qc = (T_c_w[:3, :3] @ Q[qi].T).T + T_c_w[:3, 3]; qm = (Qc[:, 2] > 0.5) & (np.abs(Qc[:, 0] / np.maximum(Qc[:, 2], 1e-3)) < 1.6) & (np.abs(Qc[:, 1] / np.maximum(Qc[:, 2], 1e-3)) < 1.2)
        if qm.any():
            quv, _ = cv2.projectPoints(Qc[qm].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), cam["K"], cam["D"]); quv = quv.reshape(-1, 2) * scale
            qu = (quv[:, 0] / BIN).astype(int); qv = (quv[:, 1] / BIN).astype(int); qd = np.linalg.norm(Qc[qm], axis=1)
            nb_w, nb_h = ws // BIN + 1, hs // BIN + 1; qin = (qu >= 0) & (qu < nb_w) & (qv >= 0) & (qv < nb_h)
            zb = np.full(nb_h * nb_w, np.inf); np.minimum.at(zb, qv[qin] * nb_w + qu[qin], qd[qin]); zb = zb.reshape(nb_h, nb_w)
            gd = np.linalg.norm(Pc[m], axis=1); bu = np.clip(u // BIN, 0, nb_w - 1); bv = np.clip(v // BIN, 0, nb_h - 1)
            ok &= gd < zb[bv, bu] + a.occ_margin
    sel = np.nonzero(m)[0][ok]; g = lut[seg[v[ok], u[ok]]]
    r_, c_ = rr[np.asarray(idx)[sel]], cc[np.asarray(idx)[sel]]
    for k in (0, 1, 2):
        mk = g == k
        if mk.any(): np.add.at(votes[k], (r_[mk], c_[mk]), 1)
    n_img += 1
    if a.debug and dbg < a.debug:   # 디버그: 투영점(거리색)을 미리보기 RGB(있으면) 위에
        pv = f"{a.seg}/preview/{cn}_{st}.jpg"; vis = cv2.imread(pv)[:, :ws] if os.path.exists(pv) else np.zeros((hs, ws, 3), np.uint8)
        vis = vis.copy(); dist = np.linalg.norm(Pc[m][ok], axis=1); col = cv2.applyColorMap((np.clip(dist / a.rmax, 0, 1) * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_JET)[:, 0, :]
        for (uu, vv, cc_) in zip(u[ok], v[ok], col): cv2.circle(vis, (int(uu), int(vv)), 2, tuple(int(q) for q in cc_), -1)
        print(f"  debug {cn} {st}: 후보 {m.sum()} 투영내 {ok.sum()}  v 분위 {np.percentile(v[ok], (5, 50, 95)) if ok.any() else '-'}  road표 {(g == 1).sum()} nonroad {(g == 2).sum()}", flush=True)
        os.makedirs(os.path.dirname(a.out) + "/vote_debug", exist_ok=True); cv2.imwrite(f"{os.path.dirname(a.out)}/vote_debug/{cn}_{st}.png", vis); dbg += 1
    if n_img % 500 == 0: print(f"  {n_img}/{len(files)}", flush=True)
np.savez_compressed(a.out, x0=x0, y0=y0, cell=a.cell, other=votes[0], road=votes[1], nonroad=votes[2])
tot = votes[1].astype(np.float32) + votes[2]; ratio = np.where(tot > 0, votes[1] / np.maximum(tot, 1), 0)
prev = np.zeros((H, W, 3), np.uint8); prev[..., 1] = (ratio * 255).astype(np.uint8); prev[..., 2] = ((1 - ratio) * 255 * (tot > 0)).astype(np.uint8); prev[has & (tot == 0)] = (80, 80, 80)
cv2.imwrite(a.out.replace(".npz", "_preview.png"), prev[::-1])
print(f"영상 {n_img} 장, 표 있는 지면 셀 {(tot > 0).mean() * 100:.1f}% (지면 셀 중 {(tot[has] > 0).mean() * 100:.1f}%), road≥0.6: {((ratio >= 0.6) & (tot >= 3)).sum() * a.cell ** 2:.0f} m²")
