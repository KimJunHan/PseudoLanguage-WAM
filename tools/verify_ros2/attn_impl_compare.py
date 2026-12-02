# 수정(2026-11-19): 새 파일 — flash-attn 경로(기본)와 HIPAD_ATTN_IMPL=sdpa 경로(Jetson Orin 용)의 학생 출력 차이를 잰다.
#   같은 프로세스에서 StudentRunner 하나를 두 번 돈다(러너 reset 으로 시간 뱅크 초기화): ① flash ② flash 재실행(결정성 기준선,
#   HIPAD_DAF_DETERMINISTIC=1 이면 0 기대) ③ sdpa. 비교: plan_speed_5hz·plan_spat_2m(6×2) 틱별 최대 절대차 [m], PID 제어 차이.
#   교사 없음(teacher_mode=none, 게이트 0) — 어텐션 커널 차이만 보기 위해. 실행: tools/verify_ros2/run_attn_compare.sh
import argparse, json, math, os, sys, time
os.environ.setdefault("HIPAD_DAF_DETERMINISTIC", "1")
import numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "ros2", "hipad_ros2_ws", "src", "hipad_ros2"))
from hipad_ros2.core.control import TrajectoryPID
from hipad_ros2.core.ego_state import EgoStateHold, ego_input_from_state
from hipad_ros2.core.replay_source import B2DClipReader
from hipad_ros2.core.student_runner import StudentRunner

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", default="configs/b2d/v2_teacher/stage2/test_e3_nuim.py")
ap.add_argument("--ckpt", default="results/hipad_b2d_laq_v2_teacher_stage2_e3_nuim/iter_176064_ema.pth")
ap.add_argument("--clip", default="AccidentTwoWays_Town12_Route1102_Weather10")
ap.add_argument("--start", type=int, default=20); ap.add_argument("--ticks", type=int, default=30)
ap.add_argument("--out", required=True)
a = ap.parse_args(); os.chdir(REPO); torch.backends.cudnn.benchmark = False
reader = B2DClipReader(os.path.join(REPO, "data", "bench2drive", "v1"), a.clip)
frames = {}
def frame_of_tick(k):
    fi = min(a.start + k // 2, len(reader) - 1)
    if fi not in frames: frames[fi] = reader.read(fi)
    return frames[fi]
runner = StudentRunner(REPO, a.cfg, a.ckpt, device="cuda", teacher_mode="none", close_loop_hz=20, deterministic=True)

def run_pass(impl):
    os.environ["HIPAD_ATTN_IMPL"] = impl
    runner.reset(f"cmp_{impl}"); hold = EgoStateHold(); ego_cur = None; outs = []; secs = []
    pid = TrajectoryPID(REPO)   # PID 는 내부 창(적분·미분)을 가지므로 경로마다 새로 만든다
    for k in range(a.ticks):
        f = frame_of_tick(k); pose = f.pose_rh(); tgt = f.target_point_lidar()
        ego = hold.update(f.speed, f.accel3_carla, f.gyro3_rh(), True)
        if k % 10 == 0: _, ego_cur = ego_input_from_state(ego.speed, ego.accel3[0], ego.gyro3[2])
        torch.cuda.synchronize(); s = time.perf_counter()
        r = runner.run(f.images_bgr, pose, f.speed, tgt, f.command, (k + 1) / 20.0, None, ego_cur, scene_id=f"cmp_{impl}")
        torch.cuda.synchronize(); secs.append(time.perf_counter() - s)
        c = pid.step(r.temporal_wp, r.spatial_wp, f.speed, r.target_point)
        outs.append((r.temporal_wp.copy(), r.spatial_wp.copy(), np.array([c.steer, c.throttle, c.brake])))
    return outs, secs

res = {}
for name in ("flash", "flash_again", "sdpa"):
    impl = "flash" if name.startswith("flash") else "sdpa"
    res[name] = run_pass(impl)
    print(f"[{name}] mean {np.mean(res[name][1][2:])*1e3:.0f} ms/tick", flush=True)

def diff(aa, bb):
    d = dict(plan_temp=[], plan_spat=[], control=[])
    for (t1, s1, c1), (t2, s2, c2) in zip(aa, bb):
        d["plan_temp"].append(float(np.abs(t1 - t2).max())); d["plan_spat"].append(float(np.abs(s1 - s2).max())); d["control"].append(float(np.abs(c1 - c2).max()))
    return {k: dict(max=max(v), mean=float(np.mean(v)), per_tick=[round(x, 5) for x in v]) for k, v in d.items()}

out = dict(clip=a.clip, ckpt=a.ckpt, ticks=a.ticks, deterministic=os.environ.get("HIPAD_DAF_DETERMINISTIC"),
           flash_vs_flash_again=diff(res["flash"][0], res["flash_again"][0]), flash_vs_sdpa=diff(res["flash"][0], res["sdpa"][0]),
           ms_per_tick={k: float(np.mean(v[1][2:]) * 1e3) for k, v in res.items()},
           flash_plan_temp_last=[[round(float(x), 3) for x in p] for p in res["flash"][0][-1][0]],
           sdpa_plan_temp_last=[[round(float(x), 3) for x in p] for p in res["sdpa"][0][-1][0]])
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: (v if k != "flash_vs_sdpa" and k != "flash_vs_flash_again" else {kk: dict(max=vv["max"], mean=vv["mean"]) for kk, vv in v.items()}) for k, v in out.items() if "last" not in k}), flush=True)
