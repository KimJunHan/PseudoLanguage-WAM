# 수정(2026-11-17): 교사 3D 탐침의 참고 상한 — 최종 LaQ-AD nuScenes 학생(이전 최종 MCMC SFT 시드 0 EMA, results/nusc_final_designation_20261114.txt)
#   의 카메라 인스턴스 특징을 기록. tools/select_splat_rescore.py dump 와 같은 추론 경로(tools/test.py 비분산·배치 1·장면 시간순)이고
#   SparsePlanDecoder.select 입력의 det_output(마지막 층 instance_feature·prediction·classification)만 기록한다(출력 불변).
#   train: 데이터셋 순서 장면 중 scene_stride 번째마다 장면 전체, val: 전체. 기존 결과 파일은 건드리지 않는다.
#   사용: CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python tools/diag/teacher3d_probe_20261117/dump_student.py --split train --tag gate1
#         (--gate0 이면 qwen_token_attn.eval_gate_scale=0.0 = 교사 경로 끔)
import argparse, copy, functools, importlib, os, sys, time
import numpy as np

ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
OUT = f"{ROOT}/results/diag_teacher3d_probe_20261117"
CFG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
CKPT = "results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s0/iter_7032_ema.pth"
TOPK = 150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gate0", action="store_true")
    ap.add_argument("--scene_stride", type=int, default=7)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max_samples", type=int, default=0)
    a = ap.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "3", "GPU3 전용(조정자 허용)"
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet.datasets import build_dataset, build_dataloader
    from mmdet.models import build_detector
    from torch.utils.data import Subset
    cfg = Config.fromfile(CFG)
    opts = {"model.head.onedecoder_head.qwen_token_attn.eval_gate_scale": 0.0} if a.gate0 else {}
    cfg.merge_from_dict(opts)
    importlib.import_module(os.path.dirname(cfg.plugin_dir).replace("/", "."))
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    ds_cfg = copy.deepcopy(cfg.data.test); ds_cfg.test_mode = True; ds_cfg.pop("samples_per_gpu", None)
    if a.split == "train":
        ds_cfg.ann_file = cfg.data.train.ann_file
        assert ds_cfg.ann_file.endswith("_train.pkl")
    ds = build_dataset(ds_cfg)
    infos = ds.data_infos
    if a.split == "train":
        starts = [0] + [i for i in range(1, len(infos)) if infos[i]["scene_token"] != infos[i - 1]["scene_token"]] + [len(infos)]
        idx = [j for k in range(0, len(starts) - 1, a.scene_stride) for j in range(starts[k], starts[k + 1])]
    else:
        idx = list(range(len(infos)))
    if a.max_samples:
        idx = idx[:a.max_samples]
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    tl = torch.load; torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, CKPT, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    qa = model.module.head.onedecoder_head.qwen_token_attn
    print("eval_gate_scale", getattr(qa, "eval_gate_scale", None), "n", len(idx), flush=True)
    pd = model.module.head.onedecoder_head.plan_decoder
    rec = {}
    orig = pd.select

    def hook(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        conf = det_output["classification"][-1].sigmoid().max(-1).values[0].float()
        o = conf.argsort(descending=True)[:TOPK]
        rec.update(conf=conf[o].cpu().numpy().astype(np.float16),
                   anchor=det_output["prediction"][-1][0][o].float().cpu().numpy().astype(np.float32),
                   feat=det_output["instance_feature"][0][o].float().cpu().numpy().astype(np.float16))
        return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = hook
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    toks, C, A, F = [], [], [], []
    t0 = time.time()
    for j, data in enumerate(loader):
        rec.clear()
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        if not rec:
            raise RuntimeError(f"{idx[j]}: select 미호출")
        toks.append(infos[idx[j]]["token"]); C.append(rec["conf"]); A.append(rec["anchor"]); F.append(rec["feat"])
        if (j + 1) % 500 == 0:
            print(f"[{j + 1}/{len(idx)}] {(time.time() - t0) / (j + 1):.3f}s/표본", flush=True)
    out = f"{OUT}/student_{a.tag}_{a.split}{'_smoke' if a.max_samples else ''}.npz"
    np.savez(out, token=np.array(toks), conf=np.stack(C), anchor=np.stack(A), feat=np.stack(F),
             ckpt=CKPT, cfg=CFG, opts=str(opts))
    print("saved", out, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
