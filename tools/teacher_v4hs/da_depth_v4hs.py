# 수정(2026-12-03): 센서 감독 교사 v4HS — 새 파일. Depth-Anything-V2-Metric-Outdoor-Small(로컬 가중치, 동결·추론만)로
#   train 표본 현재 프레임 6 캠의 조밀 깊이를 만든다. 교사 SFT 감독 정답(학습 전용)으로만 쓰고 추론 입력이 아니다.
"""출력: data/vla_teacher/v4hs/da_train_f16.npy  (N, 6, 112, 224) float16 — 미터(카메라 z 깊이, DA 출력 그대로; 스케일 정렬은
   sensor_targets_v4hs.py 에서 LiDAR 로 표본·영상별로 한다).  112×224 = 교사 448×896 격자 16×32 의 칸당 7×7 부표본(전 시야, 직접 resize 와 같은 기하).
   + da_train_tokens.json (행 순서 = data/infos/nuscenes_infos_train.pkl 순서, CAM 순서 = head_v4h.CAM_ORDER).
사용: CUDA_VISIBLE_DEVICES=3 python tools/teacher_v4hs/da_depth_v4hs.py [--limit n] [--batch 48]"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/teacher_v4h"))
DA = ROOT / "ckpts/depth_anything_v2_metric_outdoor_small"
OUT = ROOT / "data/vla_teacher/v4hs"
CAMS = ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"]   # = head_v4h.CAM_ORDER
DH, DW = 112, 224


class ImgDS(torch.utils.data.Dataset):
    def __init__(self, paths, proc):
        self.paths, self.proc = paths, proc

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image
        im = Image.open(self.paths[i]).convert("RGB")
        return self.proc(images=im, return_tensors="pt")["pixel_values"][0], i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "", "1"):
        raise SystemExit("CUDA_VISIBLE_DEVICES 명시(GPU1 금지)")
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    infos = pickle.load(open(ROOT / "data/infos/nuscenes_infos_train.pkl", "rb"))["infos"]   # 프로젝트 자체 생성 infos(신뢰 출처)
    if a.limit:
        infos = infos[:a.limit]
    N = len(infos)
    paths = [str(ROOT / i["cams"][c]["data_path"]) for i in infos for c in CAMS]
    sfx = f"_lim{a.limit}" if a.limit else ""
    fn = out / f"da_train_f16{sfx}.npy"
    done_f = out / f"da_train_f16{sfx}.done.json"
    mm = np.lib.format.open_memmap(str(fn) + ".tmp", mode="w+", dtype=np.float16, shape=(N, len(CAMS), DH, DW))
    proc = AutoImageProcessor.from_pretrained(DA)
    model = AutoModelForDepthEstimation.from_pretrained(DA, torch_dtype=torch.float32).cuda().eval()
    sha = hashlib.sha256(open(DA / "model.safetensors", "rb").read()).hexdigest()
    dl = torch.utils.data.DataLoader(ImgDS(paths, proc), batch_size=a.batch, num_workers=16, pin_memory=True)
    t0, n = time.time(), 0
    with torch.no_grad():
        for pv, idx in dl:
            dep = model(pixel_values=pv.cuda(non_blocking=True)).predicted_depth          # (B, h', w') 미터, 전 시야
            dep = torch.nn.functional.interpolate(dep[:, None], size=(DH, DW), mode="area")[:, 0]
            if not torch.isfinite(dep).all():
                raise FloatingPointError("DA 깊이 비유한 — 원인 진단 필요")
            d = dep.cpu().numpy().astype(np.float16)
            for b, i in enumerate(idx.tolist()):
                mm[i // len(CAMS), i % len(CAMS)] = d[b]
            n += len(idx)
            if n % (a.batch * 200) < a.batch:
                el = time.time() - t0
                print(f"{n}/{len(paths)} {el:.0f}s ETA {(len(paths) - n) * el / n / 60:.1f} min", flush=True)
    mm.flush(); del mm
    os.replace(str(fn) + ".tmp", fn)
    json.dump(dict(tokens=[i["token"] for i in infos], cams=CAMS, shape=[N, len(CAMS), DH, DW], da_model=str(DA), da_sha256=sha,
                   depth="camera z (DA V2 metric outdoor, max_depth 80), area-resized to 112x224 full FOV", wall_s=time.time() - t0),
              open(done_f, "w"), indent=1)
    print("DONE", fn, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
