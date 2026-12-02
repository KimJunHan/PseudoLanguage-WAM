"""수정(2026-11-16): v1.1 PDMS 경로와 v2 EPDMS 경로가 채점기에 넘기는 궤적이 비트 단위로 같은지 확인.

각 devkit 의 러너(v1.1 run_pdm_score.py:57-87, v2 run_pdm_score_one_stage.py:57-92)와 같은 순서로
  hydra agent yaml → instantiate → initialize → SceneLoader(navtest scene_filter, tokens/log_names 를 대상만으로) →
  compute_trajectory(agent_input, scene)
를 따라가 Trajectory.poses 를 뽑고, 그 devkit 의 pdm_score 가 하는 변환(transform_trajectory → get_trajectory_as_array,
제안 표본화 40 × 0.1 s)을 그 devkit 의 지표 캐시 ego_state 로 적용한 배열도 같이 저장한다.
  --mode v1|v2 : 덤프(각각 맞는 PYTHONPATH 로 따로 실행), --mode compare : 두 덤프 비교.
"""
import argparse
import lzma
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml


def dump(a):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    import navsim
    from navsim.common.dataloader import SceneLoader, MetricCacheLoader
    from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    toks = yaml.safe_load(open(a.tokens_from))
    tokens, logs = toks["tokens"], toks["log_names"]
    nav_yaml = os.path.join(os.path.dirname(navsim.__file__),
                            "planning/script/config/common/train_test_split/scene_filter/navtest.yaml")
    sf = instantiate(OmegaConf.load(nav_yaml))
    sf.log_names, sf.tokens = logs, tokens
    acfg = OmegaConf.load(a.agent_yaml)
    acfg.pred_path = a.pred
    agent = instantiate(acfg)
    agent.initialize()
    root = os.environ["OPENSCENE_DATA_ROOT"]
    kw = dict(data_path=Path(root) / "navsim_logs/test", scene_filter=sf, sensor_config=agent.get_sensor_config())
    if a.mode == "v1":
        loader = SceneLoader(sensor_blobs_path=Path(root) / "sensor_blobs/test", **kw)
    else:
        loader = SceneLoader(original_sensor_path=Path(root) / "sensor_blobs/test", **kw)
    if set(loader.tokens) != set(tokens):
        sys.exit(f"SceneLoader token 불일치 {len(loader.tokens)} vs {len(tokens)}")
    mc = MetricCacheLoader(Path(a.cache)).metric_cache_paths
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    out = {"navsim_file": navsim.__file__}
    for t in tokens:
        traj = agent.compute_trajectory(loader.get_agent_input_from_token(t), loader.get_scene_from_token(t))
        cache = pickle.load(lzma.open(mc[t], "rb"))  # 우리가 만든 지표 캐시(내부 산출물)
        ego = cache.ego_state
        pred_states = get_trajectory_as_array(transform_trajectory(traj, ego), sampling, ego.time_point)
        out[t] = dict(poses=traj.poses, dtype=str(traj.poses.dtype),
                      sampling=(traj.trajectory_sampling.num_poses, traj.trajectory_sampling.interval_length),
                      ego=np.array([ego.rear_axle.x, ego.rear_axle.y, ego.rear_axle.heading,
                                    ego.dynamic_car_state.rear_axle_velocity_2d.x, ego.time_point.time_us], dtype=np.float64),
                      pred_states=pred_states)
    pickle.dump(out, open(a.out, "wb"))
    print(f"{a.mode}: {len(tokens)} tokens dumped from {navsim.__file__}")


def compare(a):
    d1, d2 = pickle.load(open(a.v1_dump, "rb")), pickle.load(open(a.v2_dump, "rb"))
    print("v1 navsim:", d1.pop("navsim_file"), "| v2 navsim:", d2.pop("navsim_file"))
    assert set(d1) == set(d2), "token 집합 다름"
    np_, ne, ns = 0, 0, 0
    for t in d1:
        x, y = d1[t], d2[t]
        same_p = x["dtype"] == y["dtype"] and x["sampling"] == y["sampling"] and x["poses"].tobytes() == y["poses"].tobytes()
        same_e = x["ego"].tobytes() == y["ego"].tobytes()
        same_s = x["pred_states"].tobytes() == y["pred_states"].tobytes()
        np_ += same_p; ne += same_e; ns += same_s
        if not same_p:
            print("POSES DIFFER", t)
    n = len(d1)
    print(f"agent 출력 poses 비트 동일: {np_}/{n} (dtype {d1[t]['dtype']}, sampling {d1[t]['sampling']})")
    print(f"지표 캐시 초기 ego 상태 비트 동일: {ne}/{n}")
    print(f"채점기 입력 상태 배열(전역 좌표 40×0.1 s 보간) 비트 동일: {ns}/{n}")
    sys.exit(0 if np_ == n else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["v1", "v2", "compare"], required=True)
    ap.add_argument("--pred"); ap.add_argument("--agent-yaml"); ap.add_argument("--cache")
    ap.add_argument("--tokens-from", help="스모크 scene_filter yaml"); ap.add_argument("--out")
    ap.add_argument("--v1-dump"); ap.add_argument("--v2-dump")
    a = ap.parse_args()
    compare(a) if a.mode == "compare" else dump(a)
