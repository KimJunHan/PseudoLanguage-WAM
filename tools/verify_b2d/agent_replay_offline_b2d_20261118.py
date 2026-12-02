# 수정(2026-11-18): 새 파일 — CARLA 서버 없이 폐쇄루프 에이전트(hipad_b2d_laq_teacher_agent.LaQTeacherSparseAgent)를
#   기록된 B2D clip 프레임으로 열린 고리(open-loop) 재생하는 점검. 목적: 에이전트 setup(학생 체크포인트 적재 + 온라인 교사 빌더 +
#   캐시 _meta 대조) → tick(교사 2 Hz 갱신, E2 자차 줄) → 학생 추론 → PID 제어 → destroy(기록) 경로를 실제 GPU 로 끝까지 돌리고,
#   틱별 시간(교사 갱신 틱 / 학생만 틱)·GPU 메모리를 잰다. 시뮬레이터가 없으므로 주행 점수는 내지 않는다(제어 출력은 버림).
#   센서 값: 카메라 6 = clip 의 rgb jpg(BGR→BGRA, 에이전트 tick 이 CARLA 처럼 BGR 로 받음), GPS = clip anno x,y 를 lat_ref=lon_ref=0
#   기준으로 역변환, IMU = [0,0,0, 0,0,0, theta], SPEED = anno speed. 10 Hz 프레임을 20 Hz 틱에 2 번씩 넣는다(시간 측정용).
#   get_hero·get_metric_info 는 CARLA 월드·액터가 필요해 이 점검에서만 바꾼다(에이전트 소스는 그대로).
#   환경변수는 run_eval_b2d_laq_teacher_e3_nuim.sh 와 같은 것(LAQ_TEACHER_*, PYTHONPATH, IS_BENCH2DRIVE …)을 미리 설정해 둔다.
import argparse, gzip, json, math, os, sys, time
import numpy as np
import cv2
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--clip", required=True)
ap.add_argument("--ticks", type=int, default=40)
ap.add_argument("--start", type=int, default=20, help="clip 시작 프레임(10 Hz)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import carla
from agents.navigation.local_planner import RoadOption
import hipad_b2d_laq_teacher_agent as A

R = 6378137.0
def xy_to_gps(x, y):  # hipad_b2d_agent.gps_to_location 의 역(lat_ref = lon_ref = 0)
    lon = x * 180.0 / (math.pi * R)
    lat = 360.0 / math.pi * math.atan(math.exp(-y / R)) - 90.0
    return lat, lon

cd = os.path.join(REPO, "data", "bench2drive", "v1", a.clip)
nfr = len(os.listdir(os.path.join(cd, "anno")))
annos = [json.load(gzip.open(os.path.join(cd, "anno", f"{i:05d}.json.gz"))) for i in range(nfr)]
# 경로 = clip 자차 궤적(약 4 m 간격)
plan_xy = [(annos[0]["x"], annos[0]["y"])]
for an in annos[1:]:
    if math.dist(plan_xy[-1], (an["x"], an["y"])) > 4.0:
        plan_xy.append((an["x"], an["y"]))
if len(plan_xy) < 3:
    plan_xy += [(annos[-1]["x"] + 10 * k, annos[-1]["y"]) for k in (1, 2)]
gp = [({"lat": xy_to_gps(x, y)[0], "lon": xy_to_gps(x, y)[1], "z": 0.0}, RoadOption.LANEFOLLOW) for x, y in plan_xy]
gw = [(carla.Transform(carla.Location(x=float(x), y=float(y), z=0.0)), RoadOption.LANEFOLLOW) for x, y in plan_xy]

A.LaQTeacherSparseAgent.get_hero = lambda self: setattr(self, "hero_actor", None)   # CARLA 월드 없음(이 점검에서만)
agent = A.LaQTeacherSparseAgent("127.0.0.1", 0)
agent.get_metric_info = lambda: {}
conf = f"{a.cfg}+{a.ckpt}+offline_replay"
torch.cuda.reset_peak_memory_stats()
t0 = time.time(); agent.setup(conf); setup_s = time.time() - t0
agent._global_plan, agent._global_plan_world_coord = gp, gw
cams = {"CAM_FRONT": "rgb_front", "CAM_FRONT_LEFT": "rgb_front_left", "CAM_FRONT_RIGHT": "rgb_front_right",
        "CAM_BACK": "rgb_back", "CAM_BACK_LEFT": "rgb_back_left", "CAM_BACK_RIGHT": "rgb_back_right"}
recs = []
for k in range(a.ticks):
    fi = min(a.start + k // 2, nfr - 1)
    an = annos[fi]
    inp = {}
    for cid, folder in cams.items():
        im = cv2.imread(os.path.join(cd, "camera", folder, f"{fi:05d}.jpg"))
        inp[cid] = (k, np.concatenate([im, np.full(im.shape[:2] + (1,), 255, np.uint8)], 2))
    inp["bev"] = (k, np.zeros((512, 512, 4), np.uint8))
    lat, lon = xy_to_gps(an["x"], an["y"])
    inp["GPS"] = (k, np.array([lat, lon, 0.0]))
    inp["SPEED"] = (k, {"speed": np.float64(an["speed"])})   # CARLA 속도계 판독기와 같은 numpy 값(PID 가 .astype 을 씀)
    inp["IMU"] = (k, np.array([0, 0, 0, 0, 0, 0, float(an["theta"])], np.float64))
    n0 = agent.teacher_sched.n_calls if hasattr(agent, "teacher_sched") else 0
    torch.cuda.synchronize(); s = time.time()
    ctrl = agent.run_step(inp, k / 20.0)
    torch.cuda.synchronize(); dt = time.time() - s
    refreshed = agent.teacher_sched.n_calls > n0
    recs.append(dict(tick=k, frame=fi, sec=round(dt, 3), teacher=bool(refreshed), steer=round(ctrl.steer, 4),
                     throttle=round(ctrl.throttle, 4), brake=round(ctrl.brake, 4)))
    print(json.dumps(recs[-1]), flush=True)
peak_alloc = torch.cuda.max_memory_allocated() / 2**30
peak_res = torch.cuda.max_memory_reserved() / 2**30
os.environ.setdefault("SAVE_PATH", os.path.dirname(a.out))
agent.destroy()
tt = [r["sec"] for r in recs if r["teacher"]][1:]   # 첫 교사 틱(예열) 제외
st = [r["sec"] for r in recs if not r["teacher"]][2:]
res = dict(clip=a.clip, ckpt=a.ckpt, setup_s=round(setup_s, 1), ticks=len(recs), teacher_ticks=sum(r["teacher"] for r in recs),
           teacher_tick_sec_mean=round(float(np.mean(tt)), 2) if tt else None,
           student_only_tick_sec_mean=round(float(np.mean(st)), 3) if st else None,
           student_only_tick_sec_p90=round(float(np.percentile(st, 90)), 3) if st else None,
           torch_peak_alloc_gib=round(peak_alloc, 2), torch_peak_reserved_gib=round(peak_res, 2), ticks_log=recs)
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "ticks_log"}), flush=True)
