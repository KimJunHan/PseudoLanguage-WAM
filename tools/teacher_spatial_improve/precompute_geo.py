# 수정(2026-12-02): 사용자 지시 "교사 3D 공간 인지 개선(기하 위치 부호화)" — 새 파일. 카메라 영상·보정값만 입력(LiDAR·GT 미사용).
"""MF-PCG 1F 행의 현재 영상마다 Qwen2-VL 병합 시각 토큰 칸(16×29 = 464, 448×812 입력)별 기하 특징 8 개를 미리 계산한다.
  0–2 광선 방향(라이다 좌표, 단위벡터) = R_cam→lidar · K⁻¹[u,v,1] (칸 중심 화소, 원본 1600×900 좌표)
  3   지면 교차 BEV 거리 log(r) — 광선이 라이다 z = Z_GROUND 평면과 만나는 점(평평한 지면 가정, 보정값만), 하늘 쪽이면 log(200)
  4   지면 교차 여부(1/0)
  5–7 단안 거리 log(깊이 m) 칸 중앙값·최솟값·최댓값 — Depth-Anything-V2-Metric-Outdoor-Small(ckpts/, 99 MB, 동결·추론만)
출력: <out>/<CAM>/<영상 파일 이름>.npy (464, 8) float32 + index.json(행 → 파일, 격자, 모델 해시).
추론 때도 같은 입력(영상 + 보정)만으로 계산 가능 → 카메라만으로 동작."""
import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
DA = ROOT / "ckpts/depth_anything_v2_metric_outdoor_small"
Z_GROUND = -1.84      # 라이다 좌표 지면 높이(train GT 지도 높이 중앙값, docs/teacher_gaussian_perception_meanflow_20261202.md §2)
IMG_W, IMG_H = 1600, 900
PIX = 448 * 812


def qwen_grid():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    h, w = smart_resize(IMG_H, IMG_W, factor=28, min_pixels=PIX, max_pixels=PIX)
    return h, w, h // 28, w // 28


def ray_feats(info, cam, gh, gw):
    c = info["cams"][cam]
    K = np.asarray(c["cam_intrinsic"], float); R = np.asarray(c["sensor2lidar_rotation"], float); t = np.asarray(c["sensor2lidar_translation"], float)
    us = (np.arange(gw) + 0.5) / gw * IMG_W; vs = (np.arange(gh) + 0.5) / gh * IMG_H
    U, V = np.meshgrid(us, vs)
    pix = np.stack([U.ravel(), V.ravel(), np.ones(U.size)], 0)
    d = (R @ (np.linalg.inv(K) @ pix)).T
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    hit = d[:, 2] < -1e-3
    s = np.where(hit, (Z_GROUND - t[2]) / np.where(hit, d[:, 2], -1.0), 0.0)
    p = t[None] + s[:, None] * d
    r = np.where(hit, np.log(np.clip(np.hypot(p[:, 0], p[:, 1]), 0.5, 200.0)), np.log(200.0))
    return np.concatenate([d, r[:, None], hit[:, None].astype(float)], 1)


class ImgDS(torch.utils.data.Dataset):
    def __init__(self, items, proc):
        self.items, self.proc = items, proc

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image
        it = self.items[i]
        im = Image.open(it["img"]).convert("RGB")
        pv = self.proc(images=im, return_tensors="pt")["pixel_values"][0]
        return pv, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", default=[str(ROOT / "results/teacher_geom_accuracy_20261201/mf_data/train_1F.jsonl"),
                                                    str(ROOT / "results/teacher_geom_accuracy_20261201/mf_data/eval_1F.jsonl")])
    ap.add_argument("--out", default=str(ROOT / "results/teacher_spatial_improve_20261202/geo_feats"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "", "1"):
        raise RuntimeError("CUDA_VISIBLE_DEVICES 명시(GPU1 금지)")
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    infos = {}
    for pk in ("nuscenes_infos_train.pkl",):     # 프로젝트 자체 생성 infos(신뢰 출처). val 미사용
        infos.update({i["token"]: i for i in pickle.load(open(ROOT / "data/infos" / pk, "rb"))["infos"]})
    items, seen = [], set()
    for f in a.rows:
        for line in open(f):
            r = json.loads(line)
            img = r["imgs"][-1]                    # 현재 영상(1F 는 1 장)
            if img in seen:
                continue
            seen.add(img); items.append(dict(img=img, token=r["token"], cam=r["cam"]))
    if a.limit:
        items = items[:a.limit]
    H, W, gh, gw = qwen_grid()
    proc = AutoImageProcessor.from_pretrained(DA)
    model = AutoModelForDepthEstimation.from_pretrained(DA, torch_dtype=torch.float32).cuda().eval()
    sha = hashlib.sha256(open(DA / "model.safetensors", "rb").read()).hexdigest()
    todo = [i for i, it in enumerate(items) if not (out / it["cam"] / (Path(it["img"]).stem + ".npy")).exists()]
    print(f"영상 {len(items)}, 남음 {len(todo)}, 격자 {gh}×{gw} (입력 {H}×{W})", flush=True)
    dl = torch.utils.data.DataLoader(ImgDS([items[i] for i in todo], proc), batch_size=a.batch, num_workers=8)
    k = 8
    n = 0
    with torch.no_grad():
        for pv, idx in dl:
            dep = model(pixel_values=pv.cuda()).predicted_depth            # (B, h', w') 미터
            dep = torch.nn.functional.interpolate(dep[:, None], size=(gh * k, gw * k), mode="bilinear", align_corners=False)[:, 0]
            ld = torch.log(dep.clamp(0.5, 200.0)).view(-1, gh, k, gw, k).permute(0, 1, 3, 2, 4).reshape(-1, gh * gw, k * k)
            st = torch.stack([ld.median(-1).values, ld.min(-1).values, ld.max(-1).values], -1).cpu().numpy()
            if not np.isfinite(st).all():
                raise FloatingPointError("깊이 특징 비유한")
            for b, i in enumerate(idx.tolist()):
                it = items[todo[i]]
                rf = ray_feats(infos[it["token"]], it["cam"], gh, gw)
                fe = np.concatenate([rf, st[b]], 1).astype(np.float32)
                d = out / it["cam"]; d.mkdir(exist_ok=True)
                np.save(d / (Path(it["img"]).stem + ".npy"), fe)
            n += len(idx)
            if n % (a.batch * 50) < a.batch:
                print(f"{n}/{len(todo)}", flush=True)
    json.dump(dict(n_images=len(items), grid=[gh, gw], input_hw=[H, W], z_ground=Z_GROUND, da_model=str(DA), da_sha256=sha,
                   features=["ray_x", "ray_y", "ray_z", "log_ground_range", "ground_hit", "log_depth_med", "log_depth_min", "log_depth_max"]),
              open(out / "index.json", "w"), indent=1)
    print("끝", flush=True)


if __name__ == "__main__":
    main()
