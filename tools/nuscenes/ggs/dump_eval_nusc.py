# 신규(2026-12-01): GGS-N 평가 덤프(GPU 1 장, 기동은 사용자 승인 뒤 scripts/nuscenes/run_ggs_nusc_20261201.sh 에서만) — 설계 §4.2, 준비 docs/ggs_nusc_b2d_prep_20261201.md §3.
#   평가 config(configs/nuscenes/v2_teacher/ggs_20261201/test_<군>.py — test·val ann_file 이 이미 겹 B)의 data.test 를 그대로 만들고,
#   겹 B 장면 stride 4 표본(results/ggs_nusc_20261201/eval_tokens_B_stride4.json — 장면 k % 4 == 0 의 모든 프레임, pkl 순서)을
#   배치 1·순서대로·결정적 커널(HIPAD_DAF_DETERMINISTIC=1)로 추론한다(tools/select_splat_rescore.py cmd_dump 와 같은 경로·같은 기록 방식).
#   기록(표본마다): token, scene, 모델 출력 계획 plan_temp_2hz (6,2)(= 선택 모드, config 의 rescore 그대로), 정답 명령 그룹 16 모드 cls·reg(select 입력),
#   GT 자차 누적 궤적·마스크, GT 미래 상자(평가기와 같은 ds._get_fut_boxes; 미래 GT 불완전이면 None).
#   val 은 쓰지 않는다: ann_file 이 겹 B(…ggsB_train.pkl)가 아니면 멈춘다.
#   사용: CUDA_VISIBLE_DEVICES=<g> HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/nuscenes/ggs/dump_eval_nusc.py <cfg> <ckpt> --out <dir> [--max_samples N]
import argparse
import functools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
EVAL = os.path.join(ROOT, "results/ggs_nusc_20261201/eval_tokens_B_stride4.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not (cvd.isdigit() and (cvd != "0" or os.environ.get("HIPAD_ALLOW_GPU0") == "1")):
        raise SystemExit("단일 GPU 지정 필요(GPU0 은 HIPAD_ALLOW_GPU0=1)")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(결정적 평가)")
    import torch
    torch.backends.cudnn.benchmark = False
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector
    from torch.utils.data import Subset
    from tools.select_splat_rescore import SCORE_THRESH, _setup
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, "dump.pt")
    if os.path.exists(outp):
        old = torch.load(outp, map_location="cpu", weights_only=False)
        if os.path.realpath(old["checkpoint"]) != os.path.realpath(a.checkpoint) or old["smoke"] != bool(a.max_samples):
            raise SystemExit(f"{outp} 는 다른 체크포인트/설정의 기록")
        print(f"[완료] {outp} 이미 있음"); return
    cfg = _setup(a.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    if not cfg.data.test.ann_file.endswith("ggsB_train.pkl"):
        raise SystemExit(f"평가 ann_file {cfg.data.test.ann_file} 이 겹 B 가 아니다(val 금지)")
    ds = build_dataset(cfg.data.test)
    infos = ds.data_infos
    ev = json.load(open(EVAL))
    idx = list(ev["indices"])
    if [infos[i]["token"] for i in idx] != ev["tokens"]:
        raise SystemExit("평가 token 목록이 겹 B pkl 순서와 다르다")
    if a.max_samples > 0:
        idx = idx[:a.max_samples]
    set_random_seed(0, deterministic=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load
    torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, a.checkpoint, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    pd = model.module.head.onedecoder_head.plan_decoder
    gi = [tuple(t) for t in pd.anchor_types].index(("temp", "2hz"))
    rec = {}
    orig_select = pd.select

    def rec_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        cmd = int(data["gt_ego_fut_cmd"].argmax(dim=-1)[0]) if cls_preds[gi].shape[1] > 1 else 0
        conf = det_output["classification"][-1].sigmoid().max(dim=-1).values[0].float()
        rec.clear()
        rec.update(cmd=cmd, cls=cls_preds[gi][0, cmd].detach().float().cpu(), reg=reg_preds[gi][0, cmd].detach().float().cpu(),
                   n_det=int((conf >= SCORE_THRESH).sum()))
        return orig_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = rec_select
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    samples = []
    t0 = time.time()
    for j, data in enumerate(loader):
        i = idx[j]
        info = infos[i]
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        r = r.get("img_bbox", r)
        if not rec:
            raise RuntimeError(f"색인 {i}: select 가 불리지 않았다 — 기록 불가")
        m = np.asarray(info["gt_ego_fut_masks"], np.float32)
        samples.append(dict(idx=i, token=info["token"], scene=info["scene_token"], cmd=rec["cmd"], cls=rec["cls"].numpy(),
                            reg=rec["reg"].numpy(), n_det=rec["n_det"], plan=np.asarray(r["plan_temp_2hz"], np.float32),
                            gt=np.asarray(info["gt_ego_fut_trajs"], np.float32).cumsum(0)[:6, :2], gt_mask=m,
                            fut=ds._get_fut_boxes(i, info) if (m == 1).all() else None))
        rec.clear()
        if (j + 1) % 500 == 0:
            el = time.time() - t0
            print(f"[{j + 1}/{len(idx)}] {el:.0f}s ({el / (j + 1):.3f}s/표본)", flush=True)
    torch.save(dict(samples=samples, config=a.config, checkpoint=os.path.realpath(a.checkpoint), smoke=bool(a.max_samples), n=len(samples),
                    ann_file=cfg.data.test.ann_file, seconds=time.time() - t0), outp + ".tmp")
    os.replace(outp + ".tmp", outp)
    open(os.path.join(a.out, "DONE"), "w").write(f"{len(samples)}\n")
    print(f"[완료] {outp}: 표본 {len(samples)} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
