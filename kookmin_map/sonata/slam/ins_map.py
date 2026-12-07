"""RTK-INS 기반 라이다 지상 지도 (sonata/slam/.venv).

각 라이다 점을 '그 점이 찍힌 순간'의 INS 자세로 지도 좌표(EPSG:5186 축약 + 타원체고)에 올린다 (deskew 포함).
  p_map = R_enu_body(t) · (T_ins_lidar · p_lidar) + pos(t),   t = lidar stamp + point.time + OFFSET
INS body = x 전방·y 우측·z 아래(NED body), 자세 = ZYX(yaw, pitch, roll) [deg], 위치 = INS PVA 출력점.

  .venv/bin/python ins_map.py sweep  data            # 시간 오프셋·장착 위치 후보별 지도 선명도 비교
  .venv/bin/python ins_map.py build  data out_dir   # 지상(RTK fixed) 구간 전체 지도 → map.pcd, bev.npz
"""
import glob
import os
import sys

import numpy as np
import yaml
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Rot, Slerp

X_OFF, Y_OFF = 199000.0, 556000.0
CALIB = os.environ.get("SONATA_CALIB", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sonata_6cam_calib.yaml"))
R_ENU_NED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
GROUND_WINDOWS_MIN = [(0.0, 12.4), (30.0, 30.9)]        # RTK fixed 지상 구간 (traj_check 결과)


class Nav:
    """INS PVA 보간기: t(unix) → 위치(5186 축약, h), R_enu_body."""

    def __init__(self, d):
        n = np.load(f"{d}/nav.npz")["nav"]
        self.t = n[:, 1] + 315964800 - 18                       # GPS 시각 → unix
        self.t0 = self.t[0]
        tr = Transformer.from_crs("EPSG:4326", "EPSG:5186", always_xy=True)
        x, y = tr.transform(n[:, 3], n[:, 2])
        self.pos = np.c_[x - X_OFF, y - Y_OFF, n[:, 4]]
        self.status = n[:, 12]
        rb = Rot.from_euler("ZYX", n[:, [10, 9, 8]], degrees=True)   # NED ← body
        self.rot = Rot.from_matrix(R_ENU_NED @ rb.as_matrix())       # ENU ← body
        self.slerp = Slerp(self.t, self.rot)

    def pose(self, t):
        t = np.clip(t, self.t[0], self.t[-1])
        p = np.c_[[np.interp(t, self.t, self.pos[:, k]) for k in range(3)]].T
        return p, self.slerp(t)

    def rtk(self, t):
        i = np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1)
        return self.status[i] == 4


def load_calib():
    """T_ins_lidar. SONATA_MOUNT_PR="pitch,roll"(deg) 가 있으면 라이다 축 기준 소회전으로 장착 각 보정
    (mount_test*.py: 다중 스캔 노면 두께 34→11 cm, pitch -1.0 roll -1.0 권장)."""
    c = yaml.safe_load(open(CALIB))
    T = np.array(c["ins"]["T_ins_lidar"], float)
    if os.environ.get("SONATA_MOUNT_PR", "-1.0,-1.0") != "0,0":
        p, r = map(float, os.environ.get("SONATA_MOUNT_PR", "-1.0,-1.0").split(","))
        T[:3, :3] = T[:3, :3] @ Rot.from_euler("yx", [p, r], degrees=True).as_matrix()
    return T


def scan_list(d):
    fs = sorted(glob.glob(f"{d}/scans/*.npy"))
    return fs, np.array([int(os.path.basename(f)[:-4]) for f in fs]) * 1e-9


def to_map(nav, pts, t_scan, T_ins_lidar, offset, nbin=8, rmin=2.5, rmax=60.0):
    """스캔 점 → 지도 좌표 (점별 시각 nbin 개 구간으로 deskew). 차체 근처·먼 점 제외."""
    r = np.linalg.norm(pts[:, :3], axis=1)
    pts = pts[(r > rmin) & (r < rmax)]
    p_ins = pts[:, :3] @ T_ins_lidar[:3, :3].T + T_ins_lidar[:3, 3]
    tp = t_scan + offset + pts[:, 4]
    edges = np.linspace(tp.min(), tp.max() + 1e-6, nbin + 1)
    b = np.clip(np.searchsorted(edges, tp, side="right") - 1, 0, nbin - 1)
    pos, rot = nav.pose(0.5 * (edges[:-1] + edges[1:]))
    out = np.empty_like(p_ins)
    for k in range(nbin):
        m = b == k
        out[m] = rot[k].apply(p_ins[m]) + pos[k]
    return out, pts[:, 3]


def crispness(P, k=12):
    """지도 선명도: 점 이웃의 공분산 최소 고유값 제곱근(면 두께) 평균 [m]. 작을수록 선명."""
    tree = cKDTree(P)
    sel = P[np.random.default_rng(0).choice(len(P), min(20000, len(P)), replace=False)]
    _, idx = tree.query(sel, k)
    nb = P[idx] - P[idx].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", nb, nb) / k
    ev = np.linalg.eigvalsh(C)[:, 0]
    return float(np.sqrt(np.clip(ev, 0, None)).mean())


def voxel(P, s, extra=None):
    key = np.floor(P / s).astype(np.int64)
    _, u = np.unique(key, axis=0, return_index=True)
    return (P[u], extra[u]) if extra is not None else P[u]


def sweep(d):
    nav = Nav(d)
    fs, ts = scan_list(d)
    T0 = load_calib()
    # 회전이 많은 지상 구간 하나(회차 고리 포함)를 고르기: yaw 변화량이 큰 40 s 창
    yaw = np.unwrap(np.radians(np.load(f"{d}/nav.npz")["nav"][:, 10]))
    best, tb = 0, 0
    for a in np.arange(30, 12 * 60 - 40, 10):
        m = (nav.t - nav.t0 >= a) & (nav.t - nav.t0 < a + 40)
        v = np.abs(np.diff(yaw[m])).sum()
        if v > best:
            best, tb = v, a
    sel = np.nonzero((ts - nav.t0 >= tb) & (ts - nav.t0 < tb + 40))[0][::2]
    print(f"검증 구간 {tb:.0f}~{tb + 40:.0f} s (누적 회전 {np.degrees(best):.0f}°), 스캔 {len(sel)}")
    scans = [np.load(fs[i]) for i in sel]

    def build(T, off):
        P = np.concatenate([to_map(nav, s, ts[i], T, off)[0] for s, i in zip(scans, sel)])
        return voxel(P, 0.05)

    print("[시간 오프셋] (장착 = 캘리브레이션 파일)")
    for off in (0.0, 0.05, 0.09, 0.13, 0.2):
        print(f"  {off * 1000:5.0f} ms  선명도 {crispness(build(T0, off)) * 100:.2f} cm")
    print("[INS 위치 후보] (오프셋 90 ms)")
    cands = {"캘리브레이션(라이다 뒤 0.48 m)": 0.0, "위치도 그림(라이다 뒤 ~1.8 m)": -1.3, "앞 +0.5 m": 0.5}
    for name, dx in cands.items():
        T = T0.copy()
        # INS 원점을 라이다 기준 x 로 dx 만큼 옮김: p_ins = R p_l + t → t 의 x 성분(INS body 전방) 이 -dx 만큼 바뀜
        T[0, 3] -= dx
        print(f"  {name:28s} 선명도 {crispness(build(T, 0.09)) * 100:.2f} cm")


def build_map(d, out, offset=0.0, every=2, dx=1.0):
    """offset·dx 기본값 = sweep 결과(data/sweep*.log): 시간 오프셋 0 ms, INS 기준점 캘리브레이션보다 1.0 m 앞."""
    nav = Nav(d)
    fs, ts = scan_list(d)
    T = load_calib()
    T[0, 3] -= dx
    os.makedirs(out, exist_ok=True)
    rel = (ts - nav.t0) / 60
    ok = np.zeros(len(ts), bool)
    wins = GROUND_WINDOWS_MIN
    if os.environ.get("SONATA_WINDOWS"):          # "0-6.2,6.2-12.4" 처럼 분 단위 창 지정 (바퀴별 지도용)
        wins = [tuple(map(float, w.split("-"))) for w in os.environ["SONATA_WINDOWS"].split(",")]
    for a, b in wins:
        ok |= (rel >= a) & (rel < b)
    ok &= nav.rtk(ts + offset)
    sel = np.nonzero(ok)[0][::every]
    print(f"지상 RTK 스캔 {len(sel)} 개 사용")
    chunks, inten = [], []
    for j, i in enumerate(sel):
        P, I = to_map(nav, np.load(fs[i]), ts[i], T, offset)
        P, I = voxel(P, 0.05, I)
        chunks.append(P)
        inten.append(I)
        if (j + 1) % 1000 == 0:
            Pa = np.concatenate(chunks); Ia = np.concatenate(inten)
            Pa, Ia = voxel(Pa, 0.05, Ia)
            chunks, inten = [Pa], [Ia]
            print(f"  {j + 1}/{len(sel)}  점 {len(Pa):,}", flush=True)
    P = np.concatenate(chunks); I = np.concatenate(inten)
    P, I = voxel(P, 0.05, I)
    np.savez_compressed(f"{out}/map_points.npz", xyz=P.astype(np.float32), intensity=I.astype(np.float32),
                        x_off=X_OFF, y_off=Y_OFF)
    # 궤적(지도 좌표)도 저장 — 지면 추출·QGIS 표시용
    tt = ts[sel] + offset
    pos, _ = nav.pose(tt)
    np.save(f"{out}/traj.npy", np.c_[tt, pos])
    # 점별 관측 시각(동적 물체 제거용): 스캔 단위로 기록
    np.save(f"{out}/scan_times.npy", tt)
    try:
        import open3d as o3d
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        c = np.clip(I / np.percentile(I, 99), 0, 1)
        pc.colors = o3d.utility.Vector3dVector(np.c_[c, c, c])
        o3d.io.write_point_cloud(f"{out}/map.pcd", pc)
    except Exception as e:  # noqa: BLE001
        print("pcd 저장 실패:", e)
    print(f"지도 점 {len(P):,} → {out}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sweep":
        sweep(sys.argv[2])
    else:
        build_map(sys.argv[2], sys.argv[3], offset=float(os.environ.get("SONATA_T_OFF", 0.0)),
                  dx=float(os.environ.get("SONATA_INS_DX", 1.0)))
