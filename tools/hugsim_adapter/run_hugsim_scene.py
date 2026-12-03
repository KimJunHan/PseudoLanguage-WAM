# 수정(2026-12-03): HUGSIM 폐쇄루프 타당성 검사 — 새 파일(HUGSIM 원본 closed_loop.py 는 수정하지 않는다).
"""HUGSIM 시뮬레이터 쪽 러너(hugsim conda 환경, cwd = HUGSIM 저장소).
closed_loop.py 의 create_gym_env 와 같은 흐름(같은 env·traj2control·저장 형식·hugsim_evaluate)에
단계별 시간(렌더 = env.step / reset, 제어 변환, FIFO 왕복)을 더해 기록한다. AD 클라이언트는 zsh 대신 bash 로 띄운다
(이 서버에 zsh 없음). 원본과 다른 점: (1) 시간 기록, (2) info['cam_rect'] 를 넘김(클라이언트가 라이다→월드 변환에 씀),
(3) 클라이언트가 죽으면 예외로 끝냄(원본은 plan_traj None 이면 종료 — 같은 동작), (4) 최대 단계 --max_steps(원본 400).
사용:
  CUDA_VISIBLE_DEVICES=3 python run_hugsim_scene.py --scenario_path ... --base_path ... --camera_path ... \
      --kinematic_path ... --client_cmd "<클라이언트 실행 셸 명령, {out} 치환>" --tag laq_teacher_on
"""
import sys
import os
HUGSIM = os.environ.get("HUGSIM_ROOT", "/home1/irteam/data-vol1/src/HUGSIM")
os.chdir(HUGSIM)
sys.path.insert(0, HUGSIM)

import json  # noqa: E402
import pickle  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from argparse import ArgumentParser  # noqa: E402

import gymnasium  # noqa: E402
import hugsim_env  # noqa: E402,F401
import numpy as np  # noqa: E402
import open3d as o3d  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from closed_loop import to_video  # noqa: E402
from sim.utils.score_calculator import hugsim_evaluate  # noqa: E402
from sim.utils.sim_utils import traj2control, traj_transform_to_global  # noqa: E402


def run(cfg, output, max_steps, proc):
    t0 = time.time()
    env = gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output)
    t_env = time.time() - t0
    obs_pipe = os.path.join(output, 'obs_pipe')
    plan_pipe = os.path.join(output, 'plan_pipe')
    for p in (obs_pipe, plan_pipe):
        if not os.path.exists(p):
            os.mkfifo(p)
    tim = open(os.path.join(output, 'sim_timing.jsonl'), 'w')
    print(f'Ready for simulation (env init {t_env:.1f}s)', flush=True)
    observations_save, infos_save = [], []
    save_data = {'type': 'closeloop', 'frames': []}
    torch.cuda.synchronize()
    r0 = time.perf_counter()
    obs, info = env.reset()
    torch.cuda.synchronize()
    render_ms = (time.perf_counter() - r0) * 1e3
    cam_rect = env.unwrapped.cam_rect
    done, cnt, end_reason = False, 0, 'max_steps'
    while not done:
        observations_save.append(obs['rgb'])
        infos_save.append(info)
        info_c = dict(info)
        info_c['cam_rect'] = cam_rect
        w0 = time.perf_counter()
        with open(obs_pipe, "wb") as pipe:
            pipe.write(pickle.dumps((obs, info_c)))
        with open(plan_pipe, "rb") as pipe:
            # pickle: 같은 기계의 우리 AD 클라이언트가 쓰는 로컬 FIFO(HUGSIM 공식 계약)
            plan_traj = pickle.loads(pipe.read())
        ad_ms = (time.perf_counter() - w0) * 1e3
        if proc.poll() is not None:
            raise RuntimeError(f'AD 클라이언트 종료(코드 {proc.returncode}) — client 로그 확인')
        if plan_traj is None:
            raise RuntimeError('AD 클라이언트가 None 계획을 보냈다')
        c0 = time.perf_counter()
        acc, steer_rate = traj2control(plan_traj, info)
        ctrl_ms = (time.perf_counter() - c0) * 1e3
        action = {'acc': acc, 'steer_rate': steer_rate}
        torch.cuda.synchronize()
        s0 = time.perf_counter()
        obs, reward, terminated, truncated, info = env.step(action)
        torch.cuda.synchronize()
        step_ms = (time.perf_counter() - s0) * 1e3
        cnt += 1
        tim.write(json.dumps(dict(step=cnt - 1, prev_render_ms=render_ms, ad_roundtrip_ms=ad_ms, control_ms=ctrl_ms,
                                  env_step_ms=step_ms, acc=float(acc), steer_rate=float(steer_rate),
                                  rc=float(info['rc']), collision=bool(info['collision']), reward=float(reward),
                                  ego_velo=float(info['ego_velo']),
                                  gpu_max_alloc_gb=torch.cuda.max_memory_allocated() / 2**30)) + '\n')
        tim.flush()
        render_ms = step_ms
        if terminated or truncated:
            end_reason = f'terminated reward={reward}'
        done = terminated or truncated or cnt > max_steps
        imu_plan_traj = plan_traj[:, [1, 0]]
        imu_plan_traj[:, 1] *= -1
        global_traj = traj_transform_to_global(imu_plan_traj, info['ego_box'])
        save_data['frames'].append({
            'time_stamp': info['timestamp'], 'is_key_frame': True, 'ego_box': info['ego_box'],
            'obj_boxes': info['obj_boxes'], 'obj_names': ['car' for _ in info['obj_boxes']],
            'planned_traj': {'traj': global_traj, 'timestep': 0.5},
            'collision': info['collision'], 'rc': info['rc']})
    with open(obs_pipe, "wb") as pipe:
        pipe.write(pickle.dumps('Done'))
    with open(os.path.join(output, 'data.pkl'), 'wb') as wf:
        pickle.dump([save_data], wf)
    to_video(observations_save, os.path.join(output, 'video.mp4'))
    with open(os.path.join(output, 'infos.pkl'), 'wb') as wf:
        pickle.dump(infos_save, wf)
    ground_xyz = np.asarray(o3d.io.read_point_cloud(os.path.join(output, 'ground.ply')).points)
    scene_xyz = np.asarray(o3d.io.read_point_cloud(os.path.join(output, 'scene.ply')).points)
    e0 = time.time()
    results = hugsim_evaluate([save_data], ground_xyz, scene_xyz)
    with open(os.path.join(output, 'eval.json'), 'w') as f:
        json.dump(results, f)
    print(f'[sim] steps {cnt} end={end_reason} eval {time.time() - e0:.1f}s -> {results}', flush=True)
    return dict(steps=cnt, end_reason=end_reason, env_init_s=t_env, results=results)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--scenario_path", required=True)
    ap.add_argument("--base_path", required=True)
    ap.add_argument("--camera_path", required=True)
    ap.add_argument("--kinematic_path", required=True)
    ap.add_argument("--client_cmd", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max_steps", type=int, default=400)
    # 수정(2026-12-03): 적재 검사 전용 — env 생성·reset(삽입 차량 포함)만 하고 클라이언트 없이 끝낸다
    ap.add_argument("--load_only", action="store_true")
    a = ap.parse_args()
    cfg = OmegaConf.merge({"scenario": OmegaConf.load(a.scenario_path)}, {"base": OmegaConf.load(a.base_path)},
                          {"camera": OmegaConf.load(a.camera_path)}, {"kinematic": OmegaConf.load(a.kinematic_path)})
    model_path = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)
    cfg.update(OmegaConf.load(os.path.join(model_path, 'cfg.yaml')))
    cfg.model_path = model_path   # 수정: 장면 cfg.yaml 의 model_path 는 원작자 NAS 경로 — 내려받은 위치로
    # 수정(2026-12-03): 삽입 차량 경로 대응 — 시나리오 파일은 '<id>/postprocess/shadow.pth'(원작자 내부 구조)를 적지만 HF 배포는
    #   '3DRealCar/<id>/{gs.pth, wlh.json}' 이다. HUGSIM 공식 eval_render/export_multiple_scenes.py 가 배포용 시나리오를 만들 때 하는
    #   것과 같은 치환(.replace("/postprocess/shadow.pth", ""))을 하고, 파일이 없으면 즉시 실패한다(조용히 차량을 빼지 않는다).
    for actor in cfg.scenario.plan_list:
        actor[5] = str(actor[5]).replace("/postprocess/shadow.pth", "")
        d = os.path.join(cfg.base.realcar_path, actor[5])
        for fn in ("gs.pth", "wlh.json"):
            if not os.path.isfile(os.path.join(d, fn)):
                raise FileNotFoundError(f"삽입 차량 자료 없음: {os.path.join(d, fn)} (시나리오 {a.scenario_path})")
    if a.load_only:   # 수정(2026-12-03)
        t0 = time.time()
        lc_out = os.path.join(cfg.base.output_dir, "_loadcheck")
        os.makedirs(lc_out, exist_ok=True)   # env 가 ground.ply/scene.ply 를 여기에 쓴다
        env = gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=lc_out)
        obs, info = env.reset()
        print(json.dumps(dict(scenario=os.path.basename(a.scenario_path), n_actors=len(cfg.scenario.plan_list),
                              n_obj_boxes=len(info.get("obj_boxes", [])), cams=sorted(obs["rgb"].keys()),
                              rgb_shape=list(np.asarray(next(iter(obs["rgb"].values()))).shape),
                              ego_velo=float(info["ego_velo"]), load_s=round(time.time() - t0, 1))), flush=True)
        sys.exit(0)
    output = os.path.join(cfg.base.output_dir, a.tag, cfg.scenario.scene_name + "_" + cfg.scenario.mode)
    os.makedirs(output, exist_ok=True)
    cmd = a.client_cmd.replace("{out}", output)
    flog = open(os.path.join(output, 'client_stdout.txt'), 'w')
    proc = subprocess.Popen(["bash", "-c", cmd], stdout=flog, stderr=subprocess.STDOUT)
    try:
        summ = run(cfg, output, a.max_steps, proc)
        proc.wait(timeout=120)
        summ['client_returncode'] = proc.returncode
        json.dump(summ, open(os.path.join(output, 'run_summary.json'), 'w'), indent=1, default=str)
    except Exception:
        import traceback
        traceback.print_exc()
        if proc.poll() is None:
            proc.terminate()
        raise
