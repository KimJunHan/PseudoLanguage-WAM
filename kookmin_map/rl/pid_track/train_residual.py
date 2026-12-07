# 잔차 PPO 학습 (계층 제어 Cascade 위 Δδ, Δa). CARLA 서버 하나당 환경 하나(SubprocVecEnv).
#   (sv 컨테이너) python3 rl/pid_track/train_residual.py --host 172.18.0.1 --ports 2200,2300 --steps 1000000 --out rl/pid_track/runs/res_v1
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--ports", default="2200")
ap.add_argument("--steps", type=int, default=1_000_000)
ap.add_argument("--out", required=True)
ap.add_argument("--resume", default="", help="이어 학습할 zip (관측·행동 공간이 같으면 보상 가중이 달라도 됨)")
ap.add_argument("--wset", default="v1", help="보상 가중 세트 (residual_env.W_SETS)")
ap.add_argument("--lr", type=float, default=3e-4)
a = ap.parse_args()


def mk(port, i):
    def f():
        from stable_baselines3.common.monitor import Monitor

        from residual_env import ResidualEnv
        return Monitor(ResidualEnv(host=a.host, port=port, seed=i, wset=a.wset), info_keywords=("ep_done",))
    return f


if __name__ == "__main__":
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    torch.set_num_threads(4)
    ports = [int(p) for p in a.ports.split(",")]
    fns = [mk(p, i) for i, p in enumerate(ports)]
    venv = SubprocVecEnv(fns) if len(fns) > 1 else DummyVecEnv(fns)
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)
    os.makedirs(a.out, exist_ok=True)
    if a.resume:
        model = PPO.load(a.resume, env=venv, device="cpu", custom_objects=dict(learning_rate=a.lr, lr_schedule=lambda _: a.lr),
                         tensorboard_log=os.path.join(a.out, "tb"))
    else:
        model = PPO("MlpPolicy", venv, n_steps=2048, batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95, learning_rate=a.lr,
                    clip_range=0.2, ent_coef=0.0, policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.0),
                    tensorboard_log=os.path.join(a.out, "tb"), device="cpu", seed=0, verbose=1)
    cb = CheckpointCallback(save_freq=max(50_000 // len(fns), 1), save_path=a.out, name_prefix="ppo")
    model.learn(total_timesteps=a.steps, callback=cb, reset_num_timesteps=True)   # 체크포인트 이름 = 이번 실행 스텝
    model.save(os.path.join(a.out, "final"))
    venv.save(os.path.join(a.out, "vecnorm.pkl"))
