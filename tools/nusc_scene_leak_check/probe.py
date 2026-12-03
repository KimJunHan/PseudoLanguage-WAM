# 수정(2026-12-03): 새 파일 — nuScenes 순차 평가의 장면 경계 시간 상태 이월(leak) 검사.
#   배포 학생(MCMC SFT s0 EMA + train 선택 splat 재채점)을 배포 평가와 같은 규약(test_e3_nuim.py, cudnn_benchmark=False,
#   HIPAD_DAF_DETERMINISTIC=1)으로 val 앞쪽 연속 장면에 돌려 세 방식을 표본마다 비교한다.
#     seq    : 연속 장면을 한 모델로 순차 실행(배포 평가와 같음, 뱅크는 장면 경계에서 초기화되지 않음)
#     seq2   : seq 를 다시 한 번(뱅크 초기화 후) — 잡음 바닥(같은 입력 반복 실행의 차이)
#     fresh  : 장면마다 모든 시간 뱅크를 초기화한 뒤 그 장면만 실행(= 그 장면에서 새 프로세스로 시작한 것과 같은 상태)
#     reset  : seq 와 같되 model.reset_bank_on_scene_change=True(detector._maybe_reset_banks) — 수정안이 fresh 와 같은지 확인
#   결과 = 표본별 plan_temp_2hz, 검출 상자·점수, 지도 점수를 npz 로 저장하고 차이를 출력한다.
# 사용: HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=3 python tools/nusc_scene_leak_check/probe.py --n_scenes 5 --out <dir>
import argparse
import importlib
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, ".")
_orig_load = torch.load


def _load_compat(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)


torch.load = _load_compat

CFG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
CKPT = "results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s0/iter_7032_ema.pth"
SEL = "results/eval_prevfinal_m0_ema_det_sel/splat_rescore_trainsel/cfg_options.txt"
REF = "results/eval_prevfinal_m0_ema_det_sel/results.pkl"


def build(reset_flag):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.models import build_detector
    from mmdet.datasets import build_dataset
    cfg = Config.fromfile(CFG)
    opts = dict(kv.split("=", 1) for kv in open(SEL).read().split())
    opts = {k: (float(v) if k.endswith(("sigma_v", "penalty")) else v) for k, v in opts.items()}
    opts["cudnn_benchmark"] = False
    opts["model.reset_bank_on_scene_change"] = bool(reset_flag)
    cfg.merge_from_dict(opts)
    d = os.path.dirname(cfg.plugin_dir)
    importlib.import_module(".".join(d.split("/")))
    torch.backends.cudnn.benchmark = False
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", None)
    cfg.data.test.work_dir = "./work_dirs/nusc_scene_leak_check"
    ds = build_dataset(cfg.data.test)
    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, CKPT, map_location="cpu")
    return MMDataParallel(model, device_ids=[0]).eval(), ds, opts


def reset_all(model):
    dec = model.module.head.onedecoder_head
    for name in ("det_instance_bank", "map_instance_bank", "ego_instance_bank", "plan_instance_bank"):
        for bank in list(getattr(dec, name + "_list", []) or []) + [getattr(dec, name, None)]:
            if bank is not None:
                bank.reset()
    model.module._last_scene_token = None


@torch.no_grad()
def run(model, ds, idxs):
    from mmcv.parallel import collate
    out = []
    for i in idxs:
        data = collate([ds[i]], samples_per_gpu=1)
        r = model(return_loss=False, rescale=True, **data)[0]["img_bbox"]
        out.append(dict(plan=r["plan_temp_2hz"].cpu().numpy().astype(np.float64),
                        modes=r["plan_modes"].cpu().numpy(), probs=r["plan_mode_probs"].cpu().numpy(),
                        box=r["boxes_3d"].cpu().numpy() if torch.is_tensor(r["boxes_3d"]) else r["boxes_3d"].tensor.cpu().numpy(),
                        score=r["scores_3d"].cpu().numpy(), ids=r["instance_ids"].cpu().numpy(),
                        map_score=np.asarray(r["scores"])))
    return out


def stack(o):
    return {k: np.stack([x[k] for x in o]) for k in o[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_scenes", type=int, default=5)
    ap.add_argument("--start_scene", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="seq,seq2,fresh,reset")
    a = ap.parse_args()
    assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
    os.makedirs(a.out, exist_ok=True)
    model, ds, opts = build(False)
    D = importlib.import_module(model.module.__class__.__module__.split(".models")[0] + ".ops.deformable_aggregation")
    D._daf_det_forward()
    assert any("daf_det" in m for m in sys.modules), "결정적 DAF 확장이 import 되지 않았다"
    infos = ds.data_infos
    sc = [x["scene_token"] for x in infos]
    firsts = [i for i in range(len(infos)) if i == 0 or sc[i] != sc[i - 1]] + [len(infos)]
    scenes = [list(range(firsts[k], firsts[k + 1])) for k in range(a.start_scene, a.start_scene + a.n_scenes)]
    idxs = [i for s in scenes for i in s]
    ts = np.array([x["timestamp"] for x in infos]) / 1e6
    meta = dict(opts=opts, scenes=[[s[0], len(s)] for s in scenes],
                gap_from_prev_s=[float(ts[s[0]] - ts[s[0] - 1]) if s[0] > 0 else None for s in scenes])
    print(json.dumps(meta), flush=True)
    res = {}
    for mode in a.modes.split(","):
        t0 = time.time()
        reset_all(model)
        model.module.reset_bank_on_scene_change = (mode == "reset")
        if mode == "fresh":
            o = []
            for s in scenes:
                reset_all(model)
                o += run(model, ds, s)
        else:
            o = run(model, ds, idxs)
        res[mode] = stack(o)
        np.savez_compressed(os.path.join(a.out, f"{mode}.npz"), idx=np.array(idxs), **res[mode])
        print(f"[{mode}] {len(idxs)} samples {time.time() - t0:.0f}s", flush=True)
    model.module.reset_bank_on_scene_change = False
    # 배포 평가 결과(results.pkl)와 seq 비교 — 현재 코드가 배포 평가를 그대로 재현하는지
    ref = pickle.load(open(REF, "rb"))  # pickle: 저장소 자체 평가 산출물(외부 입력 아님)
    refp = np.stack([ref[i]["img_bbox"]["plan_temp_2hz"].numpy() for i in idxs])
    meta["seq_vs_resultspkl_plan_maxdiff"] = float(np.abs(res["seq"]["plan"] - refp).max()) if "seq" in res else None
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    print("seq vs results.pkl plan maxdiff", meta["seq_vs_resultspkl_plan_maxdiff"])


if __name__ == "__main__":
    main()
