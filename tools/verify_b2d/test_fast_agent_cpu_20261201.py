# 수정(2026-12-01): 새 파일 — 220 단계용 하네스 에이전트(hipad_b2d_laq_teacher_fixlog_fast_agent_20261201.py) CPU 시험. 모델·CARLA 없이.
#   T1 센서: 기반 에이전트 센서 목록에서 'bev' 만 빠지고 나머지(정책 카메라 6 대·IMU·GPS·SPEED)는 dict 가 완전히 같다.
#   T2 metric_info: 기반 run_step 과 같은 호출(매 틱 open('w') + json.dump(metric_info, f, indent=4))을 1,234 틱 흉내 낸 뒤 destroy 의 쓰기 결과가
#      원래 방식(매 틱 전체 dump)의 마지막 파일과 바이트 단위로 같다. 중간(400·800 틱 뒤) 파일은 직전 저장본(400·800 틱 시점)과 같다.
#   T3 다른 객체의 json.dump(metas 등)는 원래 json 그대로 쓴다.
#   T4 tick 의 'bev' 대체: 기반 tick 이 읽는 input_data['bev'][1][:, :, :3] 모양이 원 센서(512×512)와 같다.
#   실행: source /home1/irteam/data-vol1/hipad_env.sh; cd 저장소; PYTHONPATH=…/team_code:… CUDA_VISIBLE_DEVICES="" python -I? (아래 sys.path 설정)
import json, os, sys, tempfile, pathlib
R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
for p in (f"{R}/bench2drive/leaderboard/team_code", f"{R}/bench2drive/leaderboard", f"{R}/bench2drive/scenario_runner", "/home1/irteam/data-vol1/carla/pylib_cp310", "/home1/irteam/data-vol1/carla/CARLA_0.9.15/PythonAPI/carla", R):
    sys.path.insert(0, p)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("IS_BENCH2DRIVE", "True"); os.environ.setdefault("PLANNER_TYPE", "traj")
import numpy as np
import hipad_b2d_agent as HB
import hipad_b2d_laq_teacher_fixlog_fast_agent_20261201 as F

ok = True
def check(name, cond, msg=""):
    global ok
    print(("PASS " if cond else "FAIL ") + name + (f" — {msg}" if msg else "")); ok &= bool(cond)

# T1
base = HB.HipADAgent.sensors(object.__new__(HB.HipADAgent)) if hasattr(HB, "HipADAgent") else None
cls = [c for c in vars(HB).values() if isinstance(c, type) and "sensors" in vars(c)]
base = cls[0].sensors(object.__new__(cls[0]))
fast = F.LaQTeacherFixLogFastAgent.sensors(object.__new__(F.LaQTeacherFixLogFastAgent))
check("T1 bev 제거", [s["id"] for s in base if s["id"] != "bev"] == [s["id"] for s in fast] and "bev" in [s["id"] for s in base])
check("T1 나머지 센서 dict 동일", [s for s in base if s["id"] != "bev"] == fast)
bev = [s for s in base if s["id"] == "bev"][0]
check("T4 bev 대체 모양", (bev["height"], bev["width"]) == F._BEV_SHAPE[:2], f"{bev['height']}x{bev['width']}")

# T2·T3
class Dummy: pass
d = tempfile.mkdtemp(prefix="fastagent_")
ag = Dummy(); ag.metric_info = {}; ag.step = -1; ag.save_path = pathlib.Path(d) / "fast"; ag.save_path.mkdir()
ag._metric_last_text = ""; ag._metric_pending = None
F._PROXY._defer[id(ag.metric_info)] = ag
ref_dir = pathlib.Path(d) / "ref"; ref_dir.mkdir()
rng = np.random.default_rng(0)
mid = {}
for t in range(1234):
    ag.step = t
    ag.metric_info[t] = {"speed": float(rng.normal()), "loc": [float(x) for x in rng.normal(size=3)], "t": t}
    with open(ag.save_path / "metric_info.json", "w") as f:
        HB.json.dump(ag.metric_info, f, indent=4)          # 기반 run_step 과 같은 호출(모듈 json 이름 → 대리 객체)
    with open(ref_dir / "metric_info.json", "w") as f:
        json.dump(ag.metric_info, f, indent=4)             # 원래 방식
    if t in (401, 801):
        mid[t] = (ag.save_path / "metric_info.json").read_text()
        snap = {k: ag.metric_info[k] for k in range(t)}  # 400·800 틱 시점(step % 400 == 0, 키 0..t-1)의 dict
        check(f"T2 중간 파일 = {t - 1} 틱 저장본", json.loads(mid[t]) == json.loads(json.dumps(snap)))
F.LaQTeacherFixLogFastAgent._flush_metric(ag)
check("T2 최종 파일 바이트 동일", (ag.save_path / "metric_info.json").read_bytes() == (ref_dir / "metric_info.json").read_bytes())
with open(pathlib.Path(d) / "other.json", "w") as f:
    HB.json.dump({"x": 1}, f, indent=4)
check("T3 다른 객체 dump 원래대로", json.load(open(pathlib.Path(d) / "other.json")) == {"x": 1})
print("ALL PASS" if ok else "SOME FAIL"); sys.exit(0 if ok else 1)
