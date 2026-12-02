# 수정(2026-12-01): 새 파일 — 두 줄 대기열 가짜 실행기(CPU 시험 전용). 환경변수는 진짜 실행기와 같다. CARLA·GPU 안 씀.
#   경로 순서대로 기록을 하나씩 쓰고(조각 json), CTRL_DIR/STOP 이 생기면 rc 6. 끝나면 DONE, rc 0. DS 는 FAKE_DS_<arm> (갈래 = RUN_NAME 에서).
import json, os, re, sys, time
import xml.etree.ElementTree as ET
E = os.environ["TWOLANE_EVAL"]; run = os.environ["RUN_NAME"]; xml = os.environ["ROUTE_SET"]; ns = int(os.environ["NUM_SPLITS"])
ctl = os.environ["CTRL_DIR"]; gpu = os.environ["GPU"]
assert gpu in ("1", "3"), gpu
tag = "custom_" + os.path.basename(xml)[:-4]
ids = [r.get("id") for r in ET.parse(xml).getroot().iter("route")]
b = [len(ids) * k // ns for k in range(ns + 1)]
out = f"{E}/{run}/{tag}"; os.makedirs(f"{out}/ckpt/n{ns}", exist_ok=True); os.makedirs(f"{out}/routes/n{ns}", exist_ok=True)
open(f"{out}/routes/n{ns}/{tag}_s0of{ns}.xml", "w").write(f'<routes><route id="{ids[0]}" town="x"></route></routes>')
m = re.search(r"_(base|a|ac)_r\d|agentfix_(a|ac)_b2d220", run); arm = "official" if "hipad_official" in run else (m.group(1) or m.group(2))   # 수정(2026-12-01 오후): 공식 진단
ds = float(os.environ.get(f"FAKE_DS_{arm}" + ("_220" if "b2d220" in run else ""), "70"))
recs = {k: [] for k in range(ns)}
print(f"[가짜 실행기] {run} GPU{gpu} {xml} 경로 {len(ids)}", flush=True)
for j in range(max(b[k + 1] - b[k] for k in range(ns))):
    for k in range(ns):
        if os.path.exists(f"{ctl}/STOP"):
            print("STOP → rc 6", flush=True); sys.exit(6)
        if b[k] + j < b[k + 1]:
            rid = ids[b[k] + j]
            recs[k].append(dict(route_id=f"RouteScenario_{rid}_rep0", status="Completed", scores=dict(score_composed=ds),
                                infractions=dict(collisions_vehicle=[], collisions_layout=[], min_speed_infractions=[]),
                                meta=dict(route_length=300.0, duration_game=60.0, duration_system=600.0)))
            json.dump(dict(_checkpoint=dict(records=recs[k])), open(f"{out}/ckpt/n{ns}/{tag}_s{k}of{ns}.json", "w"))
    time.sleep(float(os.environ.get("FAKE_STEP_S", "0.3")))
open(f"{out}/DONE", "w").write("fake\n"); print("완료", flush=True); sys.exit(0)
