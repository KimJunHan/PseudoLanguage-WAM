# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 평가(실제 센서 대비).
#   val 표본마다 체크포인트의 생성기 출력(디코더 생략, PseudoSensorSparseDetector.predict_pseudo_sensor)을 미리 만든 실제 센서 BEV 정답과
#   비교해 models/pseudo_sensor/metrics.py 의 지표(IoU·높이 MAE·레이더 속도 EPE·시선 속도 MAE·방위별 첫 물체 거리 MAE)를 낸다.
#   기준선(같은 지표, 같은 표본):
#     --prior <prior_train.npz> : 입력을 보지 않는 train 칸별 평균(점유 빈도·점유 칸 평균값) — "데이터셋 사전 분포"만으로 얻는 값.
#     --shuffle-language       : 배치 안에서 언어 토큰을 다른 표본 것으로 돌려 넣는다(torch.roll) — 표본 고유 정보가 없을 때의 값.
#   변형 B 의 주장("언어 토큰이 3D 를 담는다")은 B 가 두 기준선보다 확실히 좋을 때 성립한다.
#   사용(GPU 1 장):
#     PYTHONPATH=. python tools/pseudo_sensor/eval_pseudo_sensor.py <test cfg> <ckpt> --out <json> [--prior ...] [--shuffle-language]
import argparse
import ast
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
_orig_load = torch.load


def _load(*a, **kw):  # tools/train.py 와 같은 호환 shim
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)


torch.load = _load

import projects.mmdet3d_plugin  # noqa: F401,E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import scatter  # noqa: E402
from mmcv.utils import import_modules_from_strings  # noqa: E402
from mmdet.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet.models import build_detector  # noqa: E402



def load_checked(model, path):
    """체크포인트 적재: 빠진 키는 0 개여야 하고, 남는 키는 모델의 비영속 버퍼(mmcv save_checkpoint 가 _buffers 를 그대로 저장해
    생기는 것 — 예: plan_diffusion.sqrt_ab)만 허용한다. tools/test.py(strict=False)와 같은 결과를 조용한 누락 없이 보장한다."""
    ck = torch.load(path, map_location="cpu")
    sd = ck.get("state_dict", ck)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bufs = {n for n, _ in model.named_buffers()}
    bad = [k for k in unexpected if k not in bufs]
    if missing or bad:
        raise RuntimeError(f"체크포인트 불일치 {path}: 빠진 키 {missing[:8]} / 버퍼가 아닌 남는 키 {bad[:8]}")
    for k in unexpected:   # 비영속 버퍼 값도 체크포인트 값과 같아야 한다(같은 config 로 다시 계산되는 상수)
        if not torch.allclose(dict(model.named_buffers())[k].float().cpu(), sd[k].float(), atol=1e-6):
            raise RuntimeError(f"비영속 버퍼 {k} 값이 체크포인트와 다르다")
    return ck


def eval_pipeline(cfg, target_root=None):
    """평가 파이프라인 + 정답 읽기(학습 config 의 pseudo_target_loader 와 같은 값) + Collect 키."""
    pipe = [dict(p) for p in cfg.data.test.pipeline]
    loader = [p for p in cfg.data.train.pipeline if p["type"] == "LoadPseudoSensorBEVTargets"]
    if len(loader) != 1:
        raise RuntimeError("학습 파이프라인에서 LoadPseudoSensorBEVTargets 를 찾지 못했다")
    i = [k for k, p in enumerate(pipe) if p["type"] == "NuScenesSparse4DAdaptor"][0]
    ld = dict(loader[0])
    if target_root:
        ld["root"] = target_root
    pipe.insert(i, ld)
    pipe[-1] = dict(pipe[-1], keys=list(pipe[-1]["keys"]) + ["pseudo_sensor_target"])
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint", nargs="?", default=None, help="없으면 --prior 기준선만")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prior", default=None)
    ap.add_argument("--target-root", default=None, help="정답 폴더(기본 = 학습 config 의 pseudo_target_loader.root)")
    ap.add_argument("--shuffle-language", action="store_true")
    ap.add_argument("--max-samples", type=int, default=0, help="스모크 전용")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--cfg-options", nargs="*", default=[])
    a = ap.parse_args()
    cfg = Config.fromfile(a.config)
    for kv in a.cfg_options:
        k, v = kv.split("=", 1)
        try:
            v = ast.literal_eval(v)   # 숫자·리스트·None 등 파이썬 리터럴만(코드 실행 없음)
        except (ValueError, SyntaxError):
            pass                      # 그 밖은 문자열 그대로
        cfg.merge_from_dict({k: v})
    if cfg.get("custom_imports"):
        import_modules_from_strings(**cfg.custom_imports)
    from projects.mmdet3d_plugin.models.pseudo_sensor import PseudoSensorMetric
    from projects.mmdet3d_plugin.models.pseudo_sensor.generator import PseudoSensorBEVGenerator

    dcfg = cfg.data.test.copy()
    dcfg.pipeline = eval_pipeline(cfg, a.target_root)
    dcfg.test_mode = True
    ds = build_dataset(dcfg)
    if a.max_samples:
        ds.data_infos = ds.data_infos[: a.max_samples]
        if hasattr(ds, "flag"):
            ds.flag = ds.flag[: a.max_samples]
    dl = build_dataloader(ds, samples_per_gpu=a.batch, workers_per_gpu=8, dist=False, shuffle=False)
    gen_cfg = dict(cfg.model.pseudo_sensor)
    gen_cfg.pop("type")
    cc = PseudoSensorBEVGenerator(**gen_cfg).cell_centers_metric()
    metrics = {}
    model = None
    if a.checkpoint:
        cfg.model.train_cfg = None
        model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
        load_checked(model, a.checkpoint)
        model = model.cuda().eval()
        metrics["model"] = PseudoSensorMetric(cc)
    prior = None
    if a.prior:
        prior = torch.from_numpy(np.load(a.prior)["prior"]).float()
        metrics["prior"] = PseudoSensorMetric(cc)
    if a.shuffle_language and a.batch < 2:
        raise ValueError("--shuffle-language 는 batch ≥ 2 가 필요하다")
    for k, batch in enumerate(dl):
        tgt = batch["pseudo_sensor_target"].data[0]
        if model is not None:
            data = scatter(batch, [torch.cuda.current_device()])[0]
            data.pop("pseudo_sensor_target")
            img = data.pop("img")
            if a.shuffle_language:
                for key in ("qwen_hidden", "qwen_mask", "qwen_type"):
                    data[key] = torch.roll(data[key], 1, dims=0)
            pred = model.predict_pseudo_sensor(img, **data)
            metrics["model"].update(pred, tgt)
        if prior is not None:
            metrics["prior"].update(prior[None].expand(tgt.shape[0], -1, -1, -1), tgt)
        if (k + 1) % 50 == 0:
            print(f"{(k + 1) * a.batch} 표본", flush=True)
    res = dict(config=a.config, checkpoint=a.checkpoint, shuffle_language=a.shuffle_language, cfg_options=a.cfg_options,
               **{name: m.compute() for name, m in metrics.items()})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
