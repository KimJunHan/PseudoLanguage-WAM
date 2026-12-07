"""bag 의 /camN/image_raw/compressed(jpeg) 를 지정 시각(10 Hz 프레임 표)에 가장 가까운 것만 B2D 폴더 구조로 저장.
  sonata/slam/.venv/bin/python extract_images.py BAG_DIR frames.json OUT_ROOT       (frames.json = make_frame_infos.py 출력)
저장: OUT_ROOT/<folder>/camera/rgb_<cam>/<frame_idx:05d>.jpg  (원본 1280x720 jpeg 그대로)"""
import sys, os, glob, json, numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
bag, fr, out = sys.argv[1:4]; F = json.load(open(fr)); folder = F["folder"]; cams = F["cams"]           # cams: {"cam0": "CAM_FRONT", ...}
want = {c: np.array(F["cam_stamps"][c]) for c in cams}; idx = {c: np.array(F["frame_idx"]) for c in cams}
done = {c: set() for c in cams}; n = 0
files = sorted(glob.glob(f"{bag}/*.mcap"), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
for f in files:
    with open(f, "rb") as fh:
        for sch, ch, msg, m in make_reader(fh, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=[f"/{c}/image_raw/compressed" for c in cams]):
            c = ch.topic.split("/")[1]; t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            j = np.searchsorted(want[c], t); cand = [k for k in (j - 1, j) if 0 <= k < len(want[c])]
            for k in cand:
                if abs(want[c][k] - t) < 1e-4 and k not in done[c]:
                    d = f"{out}/{folder}/camera/rgb_{cams[c].lower().replace('cam_', '')}"; os.makedirs(d, exist_ok=True)
                    open(f"{d}/{int(idx[c][k]):05d}.jpg", "wb").write(bytes(m.data)); done[c].add(k); n += 1
    print(os.path.basename(f), n, flush=True)
print("saved", n, {c: len(v) for c, v in done.items()})
