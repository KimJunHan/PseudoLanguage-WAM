# 수정(2026-12-04): 센서 감독 교사 v4HS NAVSIM 판 — 새 파일. nuScenes tools/teacher_v4hs/da_depth_v4hs.py(다른 작업자 소유, 읽기만)의
#   사본·변형. Depth-Anything-V2-Metric-Outdoor-Small(로컬 가중치, 동결·추론만, fp32)로 navtrain 표본 현재 프레임 전방 3 캠의 조밀 깊이를 만든다.
#   교사 SFT 감독 정답(학습 전용)으로만 쓰고 어떤 모델 입력도 아니다. 척도 정렬·하늘 규칙은 CPU 단계(da_fill_v4hs_navsim.py)에서 한다.
"""출력: data/vla_teacher/v4hs_navsim/da_navtrain_f16.npy (N, 3, 112, 224) float16 — 미터(카메라 z 깊이, DA 출력 그대로),
   112×224 = 교사 448×896 격자 16×32 의 칸당 7×7 부표본(전 시야, area resize). 행 순서 = targets_navtrain.json 'tokens', 캠 순서 = CN.CAMS.
nuScenes 판과 다른 점(GPU0 양보 지시 12-04): 표본을 조각(--shard 표본)으로 나눠 처리하고, 조각 경계마다 STOP 파일·마감 시각을 확인해
   멈춘다(같은 명령으로 재실행하면 끝난 조각을 건너뛰고 이어서 한다). 진행은 da_navtrain_f16.progress.json, 완료 표식은 .done.json.
사용: CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 python tools/teacher_v4h_navsim/da_depth_v4hs_navsim.py [--limit n] [--batch 48]
      [--shard 2000] [--deadline "2026-12-04 19:30"]   멈춤: touch results/teacher_v4h_navsim_20261203/DA_STOP"""
import argparse
import datetime as dt
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import common_v4_navsim as CN  # noqa: E402

DA = ROOT / "ckpts/depth_anything_v2_metric_outdoor_small"
OUT = ROOT / "data/vla_teacher/v4hs_navsim"
STOP = ROOT / "results/teacher_v4h_navsim_20261203/DA_STOP"
CAMS = list(CN.CAMS)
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
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--deadline", default="", help="이 시각(KST, 'YYYY-mm-dd HH:MM') 전에 끝나지 않을 조각은 시작하지 않는다")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd in (None, "") or any(g in cvd.split(",") for g in ("1", "2", "3")):
        raise SystemExit("CUDA_VISIBLE_DEVICES=0 만 허용(GPU1/2/3 금지)")
    if cvd == "0" and os.environ.get("HIPAD_ALLOW_GPU0") != "1":
        raise SystemExit("GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만")
    deadline = dt.datetime.strptime(a.deadline, "%Y-%m-%d %H:%M") if a.deadline else None
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    toks = json.load(open(out / "targets_navtrain.json"))["tokens"]          # 자체 생성(센서 목표와 같은 행 순서)
    if a.limit:
        toks = toks[:a.limit]
    infos = pickle.load(open(CN.NAVTRAIN_PKL, "rb"))["infos"]                 # 프로젝트 자체 생성 infos(신뢰 경로)
    by = {}
    for i in infos:
        by.setdefault(i["token"], i)
    N, C = len(toks), len(CAMS)
    paths = [by[t]["cams"][c]["data_path"] for t in toks for c in CAMS]
    sfx = f"_lim{a.limit}" if a.limit else ""
    fn = out / f"da_navtrain_f16{sfx}.npy"
    tmp = Path(str(fn) + ".tmp"); prog_f = out / f"da_navtrain_f16{sfx}.progress.json"; done_f = out / f"da_navtrain_f16{sfx}.done.json"
    if done_f.exists():
        print("이미 완료", fn); return
    shards = [(s, min(s + a.shard, N)) for s in range(0, N, a.shard)]
    prog = json.load(open(prog_f)) if (prog_f.exists() and tmp.exists()) else dict(n=N, shard=a.shard, done=[], shard_s=[])
    if prog["n"] != N or prog["shard"] != a.shard:
        raise SystemExit("진행 파일의 N·조각 크기가 다름 — 같은 인자로 재실행")
    mm = np.lib.format.open_memmap(str(tmp), mode="r+" if tmp.exists() else "w+", dtype=np.float16, shape=(N, C, DH, DW))
    proc = AutoImageProcessor.from_pretrained(DA)
    model = AutoModelForDepthEstimation.from_pretrained(DA, torch_dtype=torch.float32).cuda().eval()
    sha = hashlib.sha256(open(DA / "model.safetensors", "rb").read()).hexdigest()
    t0 = time.time()
    for si, (s, e) in enumerate(shards):
        if si in prog["done"]:
            continue
        if STOP.exists():
            print(f"STOP 파일 — 조각 {si} 앞에서 멈춤({len(prog['done'])}/{len(shards)} 완료)", flush=True); return
        if deadline is not None:
            est = np.median(prog["shard_s"]) if prog["shard_s"] else 0.0
            if dt.datetime.now() + dt.timedelta(seconds=1.2 * est) > deadline:
                print(f"마감 {a.deadline} 전에 조각 {si} 를 끝낼 수 없음 — 멈춤({len(prog['done'])}/{len(shards)} 완료)", flush=True); return
        ts = time.time()
        dl = torch.utils.data.DataLoader(ImgDS(paths[s * C:e * C], proc), batch_size=a.batch, num_workers=a.workers, pin_memory=True)
        with torch.no_grad():
            for pv, idx in dl:
                dep = model(pixel_values=pv.cuda(non_blocking=True)).predicted_depth          # (B, h', w') 미터, 전 시야
                dep = torch.nn.functional.interpolate(dep[:, None], size=(DH, DW), mode="area")[:, 0]
                if not torch.isfinite(dep).all():
                    raise FloatingPointError("DA 깊이 비유한 — 원인 진단 필요")
                d = dep.cpu().numpy().astype(np.float16)
                for b, i in enumerate(idx.tolist()):
                    j = s * C + i
                    mm[j // C, j % C] = d[b]
        mm.flush()
        prog["done"].append(si); prog["shard_s"].append(time.time() - ts)
        json.dump(prog, open(prog_f, "w"))
        nd = len(prog["done"]); el = sum(prog["shard_s"])
        print(f"조각 {si} 완료 {nd}/{len(shards)}  {time.time() - ts:.0f}s  남은 예상 {(len(shards) - nd) * el / nd / 60:.0f} min "
              f"[{dt.datetime.now():%m-%d %H:%M}]", flush=True)
    del mm
    os.replace(tmp, fn)
    json.dump(dict(tokens=toks, cams=CAMS, shape=[N, C, DH, DW], da_model=str(DA), da_sha256=sha, src_wh=[CN.SRC_W, CN.SRC_H],
                   depth="camera z (DA V2 metric outdoor, max_depth 80), area-resized to 112x224 full FOV",
                   wall_s_shards=float(sum(prog["shard_s"]))), open(done_f, "w"), indent=1)
    print("DONE", fn, f"{sum(prog['shard_s']):.0f}s", flush=True)


if __name__ == "__main__":
    main()
