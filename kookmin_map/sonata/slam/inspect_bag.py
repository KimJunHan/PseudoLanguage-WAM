"""bag(mcap) 토픽별 스키마·첫 메시지 확인 (sonata/slam/.venv)."""
import sys
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
f = sys.argv[1]
want = {"/ARN_NAV_PVA", "/ARN_RAW_IMU", "/ARN_RAW_GNSSB", "/ARN_EXT_WHLSPD", "/velodyne_points", "/cam0/image_raw/compressed",
        "/can/drive", "/can/state", "/can/control", "/ARN_EXT_GEAR"}
seen = set()
with open(f, "rb") as fh:
    r = make_reader(fh, decoder_factories=[DecoderFactory()])
    for schema, ch, msg, dec in r.iter_decoded_messages():
        if ch.topic in seen or ch.topic not in want:
            continue
        seen.add(ch.topic)
        print("=====", ch.topic, schema.name)
        if ch.topic in ("/ARN_NAV_PVA", "/ARN_RAW_GNSSB", "/ARN_RAW_IMU", "/ARN_EXT_WHLSPD"):
            print(schema.data.decode()[:1500])
        if ch.topic == "/velodyne_points":
            print("fields", [(x.name, x.offset, x.datatype) for x in dec.fields], dec.width, dec.height, dec.point_step, dec.header.frame_id)
        elif ch.topic.startswith("/cam"):
            print(dec.format, len(dec.data), dec.header.frame_id)
        else:
            print(str(dec)[:900])
        if len(seen) == len(want):
            break
