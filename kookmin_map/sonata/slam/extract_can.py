"""bag 의 CAN(/can/control, /can/drive, /can/state: Vector3Stamped)·기어 추출 → data/can.npz"""
import glob, sys
import numpy as np
from multiprocessing import Pool
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
TOP = ["/can/control", "/can/drive", "/can/state", "/ARN_EXT_GEAR"]
def one(f):
    out = {t: [] for t in TOP}
    with open(f, "rb") as fh:
        for sch, ch, msg, m in make_reader(fh, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=TOP):
            if ch.topic == "/ARN_EXT_GEAR":
                out[ch.topic].append((m.ext_sec.data + m.ext_nano_sec.data * 1e-9, m.gear_pos.data))
            else:
                out[ch.topic].append((m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.vector.x, m.vector.y, m.vector.z))
    return out
fs = sorted(glob.glob(sys.argv[1] + "/*.mcap"))
with Pool(14) as p:
    res = p.map(one, fs)
d = {}
for t in TOP:
    a = np.array([r for o in res for r in o[t]]); d[t.strip("/").replace("/", "_")] = a[np.argsort(a[:, 0])]
np.savez(sys.argv[2], **d); print({k: v.shape for k, v in d.items()})
