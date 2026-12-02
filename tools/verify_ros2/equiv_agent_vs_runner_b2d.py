# 수정(2026-11-19): 새 파일 — ROS2 패키지의 추론 코어(ros2/hipad_ros2_ws/src/hipad_ros2/hipad_ros2/core/student_runner.StudentRunner)가
#   Bench2Drive 폐쇄루프 에이전트(hipad_b2d_laq_teacher_agent.LaQTeacherSparseAgent)와 같은 원시 센서 값에서 같은 계획을 내는지 확인한다.
#   같은 프로세스에서 두 경로를 모두 돌린다(HIPAD_DAF_DETERMINISTIC=1, cudnn.benchmark False → 비트 동일 기대).
#   센서: 기록된 B2D clip(10 Hz) 프레임을 20 Hz 틱에 2 번씩(agent_replay_offline 과 같음). GPS = clip x,y 의 역변환, IMU = clip 가속도·각속도·theta.
#   경로: 에이전트의 RoutePlanner 를 clip anno 의 command_near/far 점을 돌려주는 대역으로 바꿔 두 경로가 같은 목표점을 받게 한다.
#   교사: 둘 다 학습 캐시 토큰(키프레임 규칙)을 0.5 s 마다 갱신(에이전트는 스케줄러, 러너는 시험 코드가 같은 규칙으로 공급).
#   비교: plan_speed_5hz·plan_spat_2m(6×2)·E2 자차 입력(4)·PID 제어(steer/throttle/brake) 틱별 최대 절대차. 결과 JSON.
#   실행: tools/verify_ros2/run_equiv.sh (환경변수·PYTHONPATH 설정 포함). GPU0 공용(HIPAD_ALLOW_GPU0=1).
import argparse
import json
import math
import os
import sys
import time

os.environ.setdefault("HIPAD_DAF_DETERMINISTIC", "1")

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "ros2", "hipad_ros2_ws", "src", "hipad_ros2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hipad_ros2.core.control import TrajectoryPID          # noqa: E402
from hipad_ros2.core.ego_state import EgoStateHold, ego_input_from_state   # noqa: E402
from hipad_ros2.core.frames import PoseRH, gps_to_location, world_to_lidar_xy   # noqa: E402
from hipad_ros2.core.replay_source import B2DClipReader    # noqa: E402
from hipad_ros2.core.student_runner import StudentRunner   # noqa: E402
from hipad_ros2.core.teacher_tokens import CacheTokenReader   # noqa: E402
import cache_teacher_builder as CTB                         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", default="configs/b2d/v2_teacher/stage2/test_e3_nuim.py")
ap.add_argument("--ckpt", default="results/hipad_b2d_laq_v2_teacher_stage2_e3_nuim/iter_176064_ema.pth")
ap.add_argument("--clip", default="AccidentTwoWays_Town12_Route1102_Weather10")
ap.add_argument("--start", type=int, default=20)
ap.add_argument("--ticks", type=int, default=30)
ap.add_argument("--teacher", choices=["cache", "none"], default="cache")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.chdir(REPO)
torch.backends.cudnn.benchmark = False

R_EARTH = 6378137.0


def xy_to_gps(x, y):
    lon = x * 180.0 / (math.pi * R_EARTH)
    lat = 360.0 / math.pi * math.atan(math.exp(-y / R_EARTH)) - 90.0
    return lat, lon


reader = B2DClipReader(os.path.join(REPO, "data", "bench2drive", "v1"), a.clip)
cache = CacheTokenReader(os.path.join(REPO, "data", "bench2drive", "laq_cache")) if a.teacher == "cache" else None
frames = {}


def frame_of_tick(k):
    fi = min(a.start + k // 2, len(reader) - 1)
    if fi not in frames:
        frames[fi] = reader.read(fi)
    return frames[fi]


# ---------------------------------------------------------------- agent path
import carla                                               # noqa: E402
from agents.navigation.local_planner import RoadOption     # noqa: E402
import hipad_b2d_laq_teacher_agent as A                    # noqa: E402

tok_log = []


def provider(sim_t):
    k = int(round(sim_t * 20))
    f = frame_of_tick(k)
    tt = cache.read(f.clip, f.frame, stamp_sec=sim_t)
    tok_log.append(dict(sim_t=sim_t, frame=f.frame, token=tt.meta["token"]))
    return tt


if a.teacher == "cache":
    CTB.set_provider(provider)
    os.environ["LAQ_TEACHER_BUILDER"] = "cache_teacher_builder:build"
else:
    raise SystemExit("--teacher none 은 에이전트 경로가 교사 없이 돌 수 없어 지원하지 않는다(러너 단독 시험은 test_core_gpu.py)")

A.LaQTeacherSparseAgent.get_hero = lambda self: setattr(self, "hero_actor", None)
agent = A.LaQTeacherSparseAgent("127.0.0.1", 0)
agent.get_metric_info = lambda: {}
f0 = frame_of_tick(0)
lat0, lon0 = xy_to_gps(f0.x_carla, f0.y_carla)
agent._global_plan = [({"lat": lat0, "lon": lon0, "z": 0.0}, RoadOption.LANEFOLLOW)] * 3
agent._global_plan_world_coord = [(carla.Transform(carla.Location(x=f0.x_carla, y=f0.y_carla, z=0.0)), RoadOption.LANEFOLLOW)] * 3
t0 = time.time()
agent.setup(f"{a.cfg}+{a.ckpt}+equiv")
agent.init()
agent.lat_ref, agent.lon_ref = 0.0, 0.0        # GPS 역변환 기준과 같게(fsolve 오차 제거)
cur = {"f": None}


class _Stub:
    def run_step(self, pos):
        f = cur["f"]
        return [(np.asarray(pos), RoadOption(f.command)), (f.target_carla.copy(), RoadOption(f.command_far)), (f.target_far_carla.copy(), RoadOption(f.command_far))]


agent._route_planner = _Stub()
print(f"[agent] setup {time.time() - t0:.1f}s", flush=True)

# ---------------------------------------------------------------- runner path
t0 = time.time()
runner = StudentRunner(REPO, a.cfg, a.ckpt, device="cuda", teacher_mode="tokens" if cache else "none", close_loop_hz=20,
                       deterministic=True, chdir_repo=True)
runner.reset("equiv")
pid = TrajectoryPID(REPO)
hold = EgoStateHold()
print(f"[runner] setup {time.time() - t0:.1f}s e2={runner.e2_on}", flush=True)

recs = []
worst = dict(plan_temp=0.0, plan_spat=0.0, ego_input=0.0, control=0.0, control_carla_f32=0.0, target=0.0)
# PID 입력 dtype 기록(제어 1e-8 차이 원인 추적): 두 쪽 control_pid 를 감싸 첫 호출 인자의 dtype 을 남긴다
pid_dtypes = {}
def _wrap(obj, tag):
    orig = obj.control_pid
    def f(w, sw=None, speed=None, target=None):
        pid_dtypes.setdefault(tag, dict(waypoints=str(getattr(w, "dtype", type(w))), spatial=str(getattr(sw, "dtype", type(sw))),
                                        speed=type(speed).__name__ + "/" + str(getattr(speed, "dtype", "")), target=str(getattr(target, "dtype", type(target)))))
        r = orig(w, sw, speed, target)
        calls = pid_dtypes.setdefault(tag + "_calls", [])
        if len(calls) < 3:   # 처음 3 호출의 입력(바이트 단위)과 출력을 남긴다 — 1e-8 제어 차이 추적
            calls.append(dict(w=np.ascontiguousarray(w).tobytes().hex(), sw=np.ascontiguousarray(sw).tobytes().hex(), speed=float(speed).hex(),
                              target=np.ascontiguousarray(target).tobytes().hex(), out=[float(r[0]).hex(), float(r[1]).hex(), float(r[2]).hex()],
                              out_types=[type(r[0]).__name__, type(r[1]).__name__, type(r[2]).__name__]))
        return r
    obj.control_pid = f
_wrap(agent.pidcontroller, "agent"); _wrap(pid.pid, "runner")
tt_cur, ego_cur = None, None
for k in range(a.ticks):
    f = frame_of_tick(k)
    cur["f"] = f
    lat, lon = xy_to_gps(f.x_carla, f.y_carla)
    pos_agent = gps_to_location(lat, lon, 0.0, 0.0)          # 에이전트가 쓰는 pos(GPS 왕복 오차 포함) — 러너에도 같은 값
    inp = {}
    for cam, im in f.images_bgr.items():
        inp[cam] = (k, np.concatenate([im, np.full(im.shape[:2] + (1,), 255, np.uint8)], 2))
    inp["bev"] = (k, np.zeros((512, 512, 4), np.uint8))
    inp["GPS"] = (k, np.array([lat, lon, 0.0]))
    inp["SPEED"] = (k, {"speed": np.float64(f.speed)})
    inp["IMU"] = (k, np.concatenate([f.accel3_carla, f.gyro3_carla, [f.theta]]).astype(np.float64))
    torch.cuda.synchronize(); s = time.time()
    ctrl = agent.run_step(inp, k / 20.0)
    torch.cuda.synchronize(); dt_agent = time.time() - s
    md = agent.pid_metadata
    ag_temp, ag_spat = np.asarray(md["plan_temp"], np.float32), np.asarray(md["plan_spat"], np.float32)
    ag_ego = None if agent._ego_input_cur is None else np.asarray(agent._ego_input_cur, np.float32)
    ag_tp = np.asarray(md["target_point"], np.float32)

    # runner: same raw values
    pose = PoseRH(float(pos_agent[0]), -float(pos_agent[1]), -f.theta + math.pi / 2)
    tgt = world_to_lidar_xy(pose, float(f.target_carla[0]), -float(f.target_carla[1]))
    ego = hold.update(f.speed, f.accel3_carla, f.gyro3_rh(), True)
    if k % 10 == 0:                                        # 0.5 s 갱신 규칙(교사·E2)
        tt_cur = cache.read(f.clip, f.frame, stamp_sec=(k + 1) / 20.0)
        _, ego_cur = ego_input_from_state(ego.speed, ego.accel3[0], ego.gyro3[2])
    torch.cuda.synchronize(); s = time.time()
    res = runner.run(f.images_bgr, pose, f.speed, tgt, f.command, (k + 1) / 20.0, tt_cur, ego_cur, scene_id="equiv")   # 에이전트 inputs['timestamp'] = step/20 (step 은 tick 에서 1 부터)
    torch.cuda.synchronize(); dt_runner = time.time() - s
    rc = pid.step(res.temporal_wp, res.spatial_wp, f.speed, res.target_point)

    # 제어 비교는 carla.VehicleControl 에 넣기 전 값(pid_metadata steer_traj/throttle_traj/brake_traj, float64)에 에이전트와 같은 후처리를
    # 적용해 비교한다. carla.VehicleControl 의 필드는 C++ float(32 bit) 이라 ctrl.steer 를 읽으면 float32 로 반올림된 값이 나온다(≈2e-8 차이의 원인).
    ag_brake = float(md["brake_traj"]); ag_thr = float(md["throttle_traj"])
    if ag_brake < 0.05: ag_brake = 0.0
    if ag_thr > ag_brake: ag_brake = 0.0
    ag_ctrl = dict(steer=float(np.clip(float(md["steer_traj"]), -1, 1)), throttle=float(np.clip(ag_thr, 0, 0.75)), brake=float(np.clip(ag_brake, 0, 1)))
    d = dict(plan_temp=float(np.abs(ag_temp - res.temporal_wp).max()), plan_spat=float(np.abs(ag_spat - res.spatial_wp).max()),
             ego_input=float(np.abs(ag_ego - ego_cur).max()) if (ag_ego is not None and ego_cur is not None) else float("nan"),
             control=float(max(abs(ag_ctrl["steer"] - rc.steer), abs(ag_ctrl["throttle"] - rc.throttle), abs(ag_ctrl["brake"] - rc.brake))),
             control_carla_f32=float(max(abs(ctrl.steer - rc.steer), abs(ctrl.throttle - rc.throttle), abs(ctrl.brake - rc.brake))),
             target=float(np.abs(ag_tp - res.target_point).max()))
    for kk in worst:
        if not math.isnan(d[kk]):
            worst[kk] = max(worst[kk], d[kk])
    recs.append(dict(tick=k, frame=f.frame, agent_sec=round(dt_agent, 3), runner_sec=round(dt_runner, 3), diff=d,
                     agent=dict(steer=ctrl.steer, throttle=ctrl.throttle, brake=ctrl.brake), runner=dict(steer=rc.steer, throttle=rc.throttle, brake=rc.brake)))
    print(json.dumps(recs[-1]), flush=True)

n_teacher_agent = agent.teacher_sched.n_calls
out = dict(clip=a.clip, ckpt=a.ckpt, cfg=a.cfg, ticks=a.ticks, start=a.start, deterministic=os.environ.get("HIPAD_DAF_DETERMINISTIC"),
           agent_teacher_calls=n_teacher_agent, runner_teacher_reads=len([r for r in recs if r["tick"] % 10 == 0]),
           worst_abs_diff=worst, bit_identical=all(v == 0.0 for k, v in worst.items() if k != "control_carla_f32"),
           runner_sec_mean=float(np.mean([r["runner_sec"] for r in recs][2:])), agent_sec_mean=float(np.mean([r["agent_sec"] for r in recs][2:])),
           pid_input_dtypes=pid_dtypes, tokens=tok_log, ticks_log=recs)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("ticks_log", "tokens")}), flush=True)
print("PID input dtypes:", json.dumps(pid_dtypes), flush=True)
os.environ.setdefault("SAVE_PATH", os.path.dirname(os.path.abspath(a.out)))
agent.destroy()
sys.exit(0 if out["bit_identical"] else 1)
