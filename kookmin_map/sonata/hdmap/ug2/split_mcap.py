"""GLIM 입력 mcap 을 시간 구간으로 자름 (bag 시작 기준 초).  python split_mcap.py IN.mcap OUT.mcap T0 T1"""
import sys
from mcap.reader import make_reader
from mcap.writer import Writer
inp, out, t0, t1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
with open(inp, "rb") as fi, open(out, "wb") as fo:
    r = make_reader(fi); s = r.get_summary(); start = s.statistics.message_start_time
    w = Writer(fo); w.start()
    sm = {sid: w.register_schema(sc.name, sc.encoding, sc.data) for sid, sc in s.schemas.items()}
    cm = {cid: w.register_channel(c.topic, c.message_encoding, sm.get(c.schema_id, 0), c.metadata) for cid, c in s.channels.items()}
    n = 0
    for sc, ch, m in r.iter_messages(start_time=start + int(t0 * 1e9), end_time=start + int(t1 * 1e9)):
        w.add_message(cm[ch.id], m.log_time, m.data, m.publish_time); n += 1
    w.finish(); print(out, n, "messages")
