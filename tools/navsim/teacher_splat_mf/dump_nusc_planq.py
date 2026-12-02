# 신규(2026-12-01): §7(b) 질의 대조 재기록 — tools/select_splat_rescore.py dump 와 같은 경로(train, scene_stride 4, 배치 1, 순서대로,
#   rescore box 기록)로 추론하면서 plan_refine.*.plan_cls_branch 마지막 호출 입력(align query = 계획 질의, 48 × 256)을 hook 으로 복사해
#   정답 명령 그룹 16 모드 질의(16, 256) fp16 를 기록한다. 기존 소스 무수정(hook·select 감싸기만). 모델 출력은 바뀌지 않는다.
#   단언: (1) hook 출력 cls(48) 의 [명령] 16 개 = select 에 들어간 temp 2hz cls (1e-5); (2) 기존 기록 dump.pt 와 token 순서 동일,
#         cls·reg 최대 차 ≤ 1e-4(결정적 HIPAD_DAF_DETERMINISTIC=1 재현). 어긋나면 멈춘다(건너뛰지 않음).
#   산출 <out>/planq.npz: tokens, idx, feat16 (n,16,256) fp16, cls (n,16), reg (n,16,6,2), maxdiff_cls, maxdiff_reg, ref_dump.
#   사용: CUDA_VISIBLE_DEVICES=2 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/navsim/teacher_splat_mf/dump_nusc_planq.py <cfg> <ckpt> <ref_dump_dir> --out <dir> [--max_samples N]
import argparse
import functools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
from tools.select_splat_rescore import _setup, train_dataset, subset_indices  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("checkpoint"); ap.add_argument("ref_dump")
    ap.add_argument("--out", required=True); ap.add_argument("--scene_stride", type=int, default=4)
    ap.add_argument("--max_samples", type=int, default=0); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if cvd != "2":
        raise SystemExit("이번 승인은 GPU2 만(CUDA_VISIBLE_DEVICES=2)")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(기존 기록 재현)")
    import torch
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader
    from mmdet.models import build_detector
    from torch.utils.data import Subset
    ref = torch.load(os.path.join(a.ref_dump, "dump.pt"), map_location="cpu", weights_only=False)
    if os.path.realpath(ref["checkpoint"]) != os.path.realpath(a.checkpoint) or ref["scene_stride"] != a.scene_stride:
        raise SystemExit("기존 기록과 체크포인트/stride 가 다르다")
    os.makedirs(a.out, exist_ok=True)
    cfg = _setup(a.config, None)
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    ds = train_dataset(cfg); infos = ds.data_infos
    idx = subset_indices(infos, a.scene_stride)
    if a.max_samples:
        idx = idx[:a.max_samples]
    set_random_seed(0, deterministic=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load; torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, a.checkpoint, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    pd = model.module.head.onedecoder_head.plan_decoder
    if pd.rescore_mode != "box":
        raise SystemExit("기록은 rescore_mode=box 로(기존 dump 와 같음)")
    gi = [tuple(t) for t in pd.anchor_types].index(("temp", "2hz"))
    cap, rec = {}, {}
    names = []
    for n, mod in model.module.named_modules():
        if n.startswith("head.onedecoder_head.plan_refine.") and n.endswith(".plan_cls_branch"):
            names.append(n)

            def hk(m, inp, outp):
                cap["feat"] = inp[0].detach().float().cpu().numpy().copy()
                cap["cls"] = outp.detach().float().cpu().numpy().copy()
            mod.register_forward_hook(hk)
    if not names:
        raise RuntimeError("plan_cls_branch 없음")
    orig = pd.select

    def rec_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        cmd = int(data["gt_ego_fut_cmd"].argmax(dim=-1)[0]) if cls_preds[gi].shape[1] > 1 else 0
        rec.update(cmd=cmd, ncmd=int(cls_preds[gi].shape[1]), cls=cls_preds[gi][0, cmd].detach().float().cpu().numpy(),
                   reg=reg_preds[gi][0, cmd].detach().float().cpu().numpy())
        rec["feat"], rec["hcls"] = cap["feat"].copy(), cap["cls"].copy()   # select 시점의 마지막 호출 = 선택에 쓰인 질의
        return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = rec_select
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    refs = {s["idx"]: s for s in ref["samples"]}
    T, I, F, C, R = [], [], [], [], []
    mdc = mdr = 0.0
    t0 = time.time()
    for j, data in enumerate(loader):
        i = idx[j]; cap.clear(); rec.clear()
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        if "feat" not in rec:
            raise RuntimeError(f"색인 {i}: select/hook 미호출")
        feat, hcls = rec["feat"][0], rec["hcls"][0]
        nq = feat.shape[0]
        if nq != rec["ncmd"] * 16:
            raise RuntimeError(f"질의 수 {nq} ≠ 명령 {rec['ncmd']} × 16")
        hc = hcls[..., 0].reshape(rec["ncmd"], 16)[rec["cmd"]] if hcls.shape[-1] == 1 else None
        if hc is None or not np.allclose(hc, rec["cls"], atol=1e-5, rtol=0):
            raise RuntimeError(f"색인 {i}: hook cls ≠ select cls (hook 모양 {hcls.shape})")
        f16 = feat.reshape(rec["ncmd"], 16, -1)[rec["cmd"]]
        r0 = refs[i]["cmd_rec"]
        if refs[i]["token"] != infos[i]["token"]:
            raise RuntimeError("기존 기록 token 불일치")
        mdc = max(mdc, float(np.abs(r0["cls"].numpy() - rec["cls"]).max()))
        mdr = max(mdr, float(np.abs(r0["reg"].numpy() - rec["reg"]).max()))
        if mdc > 1e-4 or mdr > 1e-4:
            raise RuntimeError(f"색인 {i}: 기존 기록과 다름 cls {mdc} reg {mdr} — 재현 조건 위반")
        T.append(infos[i]["token"]); I.append(i); F.append(f16.astype(np.float16)); C.append(rec["cls"]); R.append(rec["reg"][:, :6])
        if (j + 1) % 500 == 0:
            print(f"[{j + 1}/{len(idx)}] {time.time() - t0:.0f}s maxdiff cls {mdc:.2e} reg {mdr:.2e}", flush=True)
    np.savez(os.path.join(a.out, "planq.tmp.npz"), tokens=np.array(T), idx=np.array(I), feat16=np.stack(F), cls=np.stack(C), reg=np.stack(R),
             maxdiff_cls=mdc, maxdiff_reg=mdr, ref_dump=a.ref_dump, hooked=json.dumps(names), smoke=bool(a.max_samples))
    os.replace(os.path.join(a.out, "planq.tmp.npz"), os.path.join(a.out, "planq.npz"))
    print(f"[완료] {len(T)} 표본 {time.time() - t0:.0f}s maxdiff cls {mdc:.2e} reg {mdr:.2e}", flush=True)


if __name__ == "__main__":
    main()
