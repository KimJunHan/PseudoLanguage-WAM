"""HiP-AD 체크포인트에서 kmeans anchor(.npy)를 복원한다.

config는 모델 생성 시 data/kmeans/*.npy 를 np.load 하지만, 모든 anchor는
nn.Parameter 라서 load_checkpoint 시 체크포인트 값으로 덮어쓴다.
→ Bench2Drive 데이터셋(수백 GB) 없이 추론만 하기 위해 shape이 맞는 npy를 만든다.
"""
import argparse
import os

import numpy as np
import torch

P = "head.onedecoder_head."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/opt/HiP-AD/ckpts/hipad_stage2.pth")
    ap.add_argument("--out", default="/opt/HiP-AD/data/kmeans")
    args = ap.parse_args()

    sd = torch.load(args.ckpt, map_location="cpu")["state_dict"]
    os.makedirs(args.out, exist_ok=True)

    det = sd[P + "det_instance_bank.anchor"].numpy()          # (900, 11)
    mp = sd[P + "map_instance_bank.anchor"].numpy()           # (100, 40) -> (100, 20, 2)
    motion = sd[P + "motion_anchor"].numpy()                  # (9, 6, 6, 2)
    plan = sd[P + "plan_instance_bank.anchor"].numpy()        # (480, 12) = 10 types x 48

    # plan 파일은 (6 cmd, 8 mode, 6 ts, 2) 형태. 값은 체크포인트로 덮어써지므로 shape만 중요
    plan_2m = plan[48:96].reshape(6, 8, 6, 2)                 # ("spat","2m")
    plan_5m = plan[144:192].reshape(6, 8, 6, 2)               # ("spat","5m")

    files = {
        "b2d_det_900.npy": det,
        "b2d_map_100.npy": mp.reshape(mp.shape[0], -1, 2),
        "b2d_motion_6.npy": motion,
        "b2d_plan_spat_6x8_2m.npy": plan_2m,
        "b2d_plan_spat_6x8_5m.npy": plan_5m,
    }
    for name, arr in files.items():
        np.save(os.path.join(args.out, name), arr.astype(np.float32))
        print(f"{name:28s} {arr.shape}")


if __name__ == "__main__":
    main()
