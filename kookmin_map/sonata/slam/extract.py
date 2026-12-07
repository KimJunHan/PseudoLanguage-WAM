"""소나타 bag(mcap) → SLAM/지도용 numpy 추출 (sonata/slam/.venv, mcap 파일마다 병렬).

출력 (OUT/):
  nav.npz      ARN_NAV_PVA 100 Hz: t(ROS stamp), gps_t, lat, lon, h, vn, ve, vd, roll, pitch, yaw, 상태 4종
  gnss.npz     ARN_RAW_GNSSB 5 Hz: t, lat, lon, h, h_acc, v_acc, num_sv, fixed_type
  whl.npz      ARN_EXT_WHLSPD: t(ext), left, right
  cams.npz     cam0~5 타임스탬프 (+ 파일·오프셋 없이 시간만; 영상은 필요할 때 다시 읽음)
  scans/<t_ns>.npy  velodyne 스캔 (N x 5 float32: x, y, z, intensity, time) — --lidar-every 마다 하나

    .venv/bin/python extract.py BAG_DIR OUT [--lidar-every 1] [--jobs 12]
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

VLP_DT = np.dtype({"names": ["x", "y", "z", "i", "ring", "t"],
                   "formats": ["<f4", "<f4", "<f4", "<f4", "<u2", "<f4"],
                   "offsets": [0, 4, 8, 12, 16, 18], "itemsize": 22})


def stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def one(args):
    path, out, every = args
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    nav, gnss, whl, cams = [], [], [], {f"cam{i}": [] for i in range(6)}
    nscan = 0
    k = 0
    topics = ["/ARN_NAV_PVA", "/ARN_RAW_GNSSB", "/ARN_EXT_WHLSPD", "/velodyne_points"]
    with open(path, "rb") as fh:
        r = make_reader(fh, decoder_factories=[DecoderFactory()])
        # 카메라는 디코딩 없이 log_time 만
        for sch, ch, msg in r.iter_messages(topics=[f"/cam{i}/image_raw/compressed" for i in range(6)]):
            cams[ch.topic.split("/")[1]].append(msg.log_time)
        fh.seek(0)
        r = make_reader(fh, decoder_factories=[DecoderFactory()])
        for sch, ch, msg, m in r.iter_decoded_messages(topics=topics):
            tp = ch.topic
            if tp == "/ARN_NAV_PVA":
                nav.append((stamp(m.header), m.week.data * 604800 + m.sec.data + m.nano_sec.data * 1e-9,
                            m.lat.data, m.lon.data, m.height.data, m.vel_n.data, m.vel_e.data, m.vel_d.data,
                            m.roll.data, m.pitch.data, m.yaw.data, m.align_status.data, m.pos_status.data,
                            m.heading_status.data, m.att_status.data))
            elif tp == "/ARN_RAW_GNSSB":
                gnss.append((stamp(m.header), m.lat.data, m.lon.data, m.height.data, m.horizontal_acc.data,
                             m.vertical_acc.data, m.num_sv.data, m.fixed_type.data))
            elif tp == "/ARN_EXT_WHLSPD":
                whl.append((m.ext_sec.data + m.ext_nano_sec.data * 1e-9, m.whl_spd_left.data, m.whl_spd_right.data))
            else:
                k += 1
                if (k - 1) % every:
                    continue
                a = np.frombuffer(bytes(m.data), VLP_DT)
                pts = np.stack([a["x"], a["y"], a["z"], a["i"], a["t"]], 1).astype(np.float32)
                pts = pts[np.isfinite(pts[:, 0]) & (np.abs(pts[:, :3]).sum(1) > 0.1)]
                t_ns = m.header.stamp.sec * 1_000_000_000 + m.header.stamp.nanosec
                np.save(f"{out}/scans/{t_ns}.npy", pts)
                nscan += 1
    base = os.path.basename(path)
    np.savez(f"{out}/parts/{base}.npz", nav=np.array(nav), gnss=np.array(gnss), whl=np.array(whl),
             **{c: np.array(v, np.int64) for c, v in cams.items()})
    return base, len(nav), nscan


def main():
    bag, out = sys.argv[1], sys.argv[2]
    every = int(sys.argv[sys.argv.index("--lidar-every") + 1]) if "--lidar-every" in sys.argv else 1
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 12
    os.makedirs(f"{out}/scans", exist_ok=True)
    os.makedirs(f"{out}/parts", exist_ok=True)
    files = sorted(glob.glob(f"{bag}/*.mcap"), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    with Pool(jobs) as pool:
        for base, n_nav, n_scan in pool.imap_unordered(one, [(f, out, every) for f in files]):
            print(f"{base}: nav {n_nav}, scans {n_scan}", flush=True)
    parts = [np.load(f"{out}/parts/{os.path.basename(f)}.npz") for f in files]
    cat = lambda k: np.concatenate([p[k] for p in parts if len(p[k])])
    nav = cat("nav"); nav = nav[np.argsort(nav[:, 0])]
    np.savez(f"{out}/nav.npz", nav=nav, cols=np.array("t gps_t lat lon h vn ve vd roll pitch yaw align pos_st head_st att_st".split()))
    g = cat("gnss"); np.savez(f"{out}/gnss.npz", gnss=g[np.argsort(g[:, 0])],
                              cols=np.array("t lat lon h h_acc v_acc num_sv fixed".split()))
    w = cat("whl"); np.savez(f"{out}/whl.npz", whl=w[np.argsort(w[:, 0])])
    np.savez(f"{out}/cams.npz", **{f"cam{i}": np.sort(cat(f"cam{i}")) for i in range(6)})
    print("done", nav.shape, g.shape)


if __name__ == "__main__":
    main()
