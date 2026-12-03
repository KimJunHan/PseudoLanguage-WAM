# 수정(2026-12-03): B2D 학생 자차 속도 지름길 개방루프 반사실 진단(새 파일, 학습·평가 코드 무변경).
#   B2D val(test_e3_nuim.py 파이프라인, 학습 캐시 교사 토큰 그대로)에서 학생 E2 자차 입력(ego_input_encoder 입력)의 속도 값만 바꿔
#   계획 끝 거리를 잰다. 교사 프롬프트 속도 채널은 바꾸지 않는다(캐시 고정) — 학생 직접 입력 채널만의 민감도.
#   표본마다 시간 뱅크를 reset() 해 시간 기억 없이 단일 프레임으로 본다(HUGSIM step 0 과 같은 조건).
import argparse, json, sys
import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/b2d/v2_teacher/stage2/test_e3_nuim.py")
    ap.add_argument("--ckpt", default="results/b2d_grpo_20261112/runs/full_s0/final_ema.pth")
    ap.add_argument("--n_per_bin", type=int, default=30)
    ap.add_argument("--speeds", default="0,1,3,6,10")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import importlib, os
    from mmcv import Config
    from mmcv.parallel import MMDataParallel, collate
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.models import build_detector
    from mmdet.datasets import build_dataset
    cfg = Config.fromfile(a.config)
    importlib.import_module(".".join(os.path.dirname(cfg.plugin_dir).split("/")))
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    ds = build_dataset(cfg.data.test)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, a.ckpt, map_location="cpu")
    model = MMDataParallel(model, device_ids=[0]).eval()
    dec = [m for m in model.modules() if hasattr(m, "ego_input_encoder")][0]
    banks = [m for n, m in model.named_modules() if hasattr(m, "reset") and "bank" in type(m).__name__.lower()]
    sc0 = float(dec.ego_input_scale[0])
    state = dict(v=None)

    def hook(mod, inp):
        if state["v"] is None:
            return None
        x = inp[0].clone()
        x[:, 0] = state["v"] / sc0
        return (x,)
    dec.ego_input_encoder.register_forward_pre_hook(hook)
    # 속도 구간별 고정 난수 표집(val 고정 간격 후보 중)
    cand = list(range(0, len(ds), 7))
    v_of = {i: float(ds.ego_input[i][0]) for i in cand}   # [속도, 종가속, yaw rate, 유효]
    rng = np.random.default_rng(0)
    pick = []
    vs = np.array([v_of[i] for i in cand]); cand = np.array(cand)
    for lo, hi in [(0, 1.0), (1.0, 5.0), (5.0, 40.0)]:
        c = cand[(vs >= lo) & (vs < hi)]
        pick += list(rng.choice(c, size=min(a.n_per_bin, len(c)), replace=False))
    speeds = [float(x) for x in a.speeds.split(",")]
    out = open(a.out, "w")
    for n, i in enumerate(pick):
        item = ds[int(i)]
        data = collate([item], samples_per_gpu=1)
        for name, v in [("v_true", None)] + [(f"v={s:g}", s) for s in speeds]:
            for b in banks:
                b.reset()
            state["v"] = v
            with torch.no_grad():
                res = model(return_loss=False, rescale=True, **data)
            bb = res[0]["img_bbox"] if "img_bbox" in res[0] else res[0]
            row = dict(n=n, idx=int(i), cond=name, v_true=v_of[int(i)], v_in=v)
            for k in ("plan_temp_2hz", "plan_speed_5hz", "plan_temp_5hz", "plan_spat_2m"):
                if k in bb:
                    row[k] = np.asarray(bb[k].cpu().float().numpy()).round(3).tolist()
            out.write(json.dumps(row) + "\n"); out.flush()
        print(f"[{n+1}/{len(pick)}] v {v_of[int(i)]:.1f}", flush=True)


if __name__ == "__main__":
    main()
