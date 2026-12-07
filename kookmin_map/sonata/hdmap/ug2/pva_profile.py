"""bag 의 ARN_NAV_PVA → 시간별 높이·RTK 상태·위치 (층 구간 찾기). 1 Hz 로 저장 + 그림"""
import sys, glob, numpy as np, csv
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
D = sys.argv[1]; out = sys.argv[2]
files = sorted(glob.glob(D + "/*.mcap"), key=lambda f: int(f.rsplit("_", 1)[1].split(".")[0]))
rows, n = [], 0
for f in files:
    with open(f, "rb") as fh:
        r = make_reader(fh, decoder_factories=[DecoderFactory()])
        for sch, ch, msg, m in r.iter_decoded_messages(topics=["/ARN_NAV_PVA"]):
            n += 1
            if n % 100: continue
            rows.append((msg.log_time / 1e9, m.lat.data, m.lon.data, m.height.data, int(m.pos_status.data)))
R = np.array(rows); t = R[:, 0] - R[0, 0]
with open(out + ".csv", "w") as fh:
    w = csv.writer(fh); w.writerow(["t", "lat", "lon", "h", "status"]); [w.writerow([round(a, 1), b, c, round(d, 2), e]) for a, (_, b, c, d, e) in zip(t, R)]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax[0].plot(t, R[:, 3]); ax[0].set_ylabel("INS height m"); ax[1].plot(t, R[:, 4], ".", ms=2); ax[1].set_ylabel("pos_status"); ax[1].set_xlabel("s")
fig.savefig(out + ".png", dpi=70, bbox_inches="tight")
st = R[:, 4]; print("status counts", {int(k): int((st == k).sum()) for k in np.unique(st)})
for a in range(0, int(t[-1]) + 1, 30):
    k = np.searchsorted(t, a); print(f"t {a:4d}s h {R[k,3]:7.2f} st {int(R[k,4])} lat {R[k,1]:.6f} lon {R[k,2]:.6f}")
