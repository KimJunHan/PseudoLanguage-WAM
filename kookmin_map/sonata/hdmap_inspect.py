"""bag 스키마·시간 관계 점검 (GLIM 입력 bag 변환용). sonata/slam/.venv 의 mcap 모듈 사용."""
import sys, glob, numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
files = sorted(glob.glob(sys.argv[1] + "/*.mcap"), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))[:2]
want = {"/velodyne_points", "/ARN_RAW_IMU", "/ARN_NAV_PVA", "/ARN_RAW_GNSSB", "/cam0/image_raw/compressed"}
first = {}; stats = {}
for f in files:
    with open(f, "rb") as fh:
        r = make_reader(fh, decoder_factories=[DecoderFactory()])
        for sch, ch, msg, m in r.iter_decoded_messages(topics=list(want)):
            t = ch.topic; st = stats.setdefault(t, {"n": 0, "log": [], "hdr": []}); st["n"] += 1
            lt = msg.log_time * 1e-9; st["log"].append(lt)
            h = getattr(m, "header", None); ht = (h.stamp.sec + h.stamp.nanosec * 1e-9) if h is not None else None
            if ht is not None: st["hdr"].append(ht)
            if t not in first:
                first[t] = (sch.name, sch.data.decode(errors="replace")[:1800], m)
for t, (name, defn, m) in first.items():
    print("=====", t, name); 
    if t != "/velodyne_points": print(defn)
    if t == "/ARN_RAW_IMU" or t == "/ARN_RAW_GNSSB" or t == "/ARN_NAV_PVA":
        print("sample:", {k: getattr(m, k) for k in dir(m) if not k.startswith("_") and not callable(getattr(m, k)) and k != "header"})
    if t == "/velodyne_points": print("fields", [(f.name, f.offset, f.datatype) for f in m.fields], "w", m.width, "h", m.height, "point_step", m.point_step, "frame", m.header.frame_id)
for t, st in stats.items():
    log = np.array(st["log"]); hdr = np.array(st["hdr"]) if st["hdr"] else None
    rate = (len(log) - 1) / (log[-1] - log[0]) if len(log) > 1 else 0
    print(f"{t:28s} n={st['n']:6d} rate={rate:6.1f} Hz log {log[0]:.3f}..{log[-1]:.3f}" + (f"  hdr-log median {np.median(hdr - log):+.3f} s (p5 {np.percentile(hdr-log,5):+.3f} p95 {np.percentile(hdr-log,95):+.3f})" if hdr is not None else ""))
