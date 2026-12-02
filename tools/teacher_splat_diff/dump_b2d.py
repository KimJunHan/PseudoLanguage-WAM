# 신규(2026-12-02): Teacher-Splatted Selective Diffusion L1 B2D train 선별 기록(docs/teacher_splatted_diffusion_20261202.md §4.1, §7).
#   tools/nusc_action_head/dump_b2d.py(행동 머리 B2D 기록, --kf_shard 흐름)와 같은 평가 경로: config configs/b2d/v2_teacher/stage2/test_e3_nuim.py,
#   GRPO full_s0 EMA, 비분산·배치 1·순서대로, HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark False, set_random_seed(0).
#   train 은 교사 키프레임 흐름(2 Hz, 데이터셋 순서)만 추론한다(행동 머리 기록과 같은 근거). 부분집합 = 키프레임 흐름의 클립을 stride 로 고름(첫 클립 포함).
#   모든 추론 프레임이 교사 답 키프레임이라 모든 프레임에 교사 장이 있다.
#   B2D 학생은 GRPO s0 하나 → '3 시드' = 확산 추론 잡음 시드 infer_seed ∈ {0, 1, 2}(사전 등록 §4.1). O 군도 같은 잡음 시드를 쓴다.
#   계획 앵커 = 10 군 × 48(anchor_types 순서): 시간·속도 군 τ = (j+1)/hz, 공간 군 τ = 호 길이 / 자차 속력(ego_vel[0]; < 0.5 m/s 면 (j+1)·0.5).
#   기록: token, scene(clip), plan_temp_2hz(배포 선택 sel 의 temp_2hz), reg_temp_2hz (48,6,2), sel, gt (6,2), gt_mask, boxes·attr(ST-P3 충돌 재계산).
#   사용: CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/teacher_splat_diff/dump_b2d.py --seed s --arm T --out DIR
import argparse
import copy
import functools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.nusc_action_head.dump_b2d import CONFIG, CKPT, EGO_IN, teacher_tokens  # noqa: E402

ARMS = {"O": ("off", True, True), "T": ("teacher", True, True), "S": ("teacher", True, True),
        "Td": ("teacher", False, True), "Tr": ("teacher", True, False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, help="추론 잡음 시드 infer_seed"); ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--clip_stride", type=int, default=16)
    ap.add_argument("--max_samples", type=int, default=0); ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not (cvd.isdigit() and cvd != "1" and (cvd != "0" or os.environ.get("HIPAD_ALLOW_GPU0") == "1")):
        raise SystemExit("단일 GPU(0·2·3, GPU0 은 HIPAD_ALLOW_GPU0=1) — GPU1 금지")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요")
    import torch
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector
    from torch.utils.data import Subset
    from tools.select_splat_rescore import _setup
    from tools.teacher_splat_diff import field as FL
    from tools.teacher_splat_diff import field_ggs as FG

    cfg = _setup(CONFIG, {"cudnn_benchmark": False})
    torch.set_num_threads(1)   # 교사 장 CPU 연산(teacher_gaussians)이 fork 데이터 워커와 OMP 스레드 풀을 공유해 종료 때 회전 대기(스모크 16:53 확인) → 주 프로세스 CPU 스레드 1
    torch.backends.cudnn.benchmark = False
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    dcfg = copy.deepcopy(cfg.data.test); dcfg.test_mode = True; dcfg.pop("samples_per_gpu", None)
    dcfg.ann_file = cfg.data.train.ann_file; dcfg.ego_input_file = EGO_IN.format("train")
    for k in ("ann_file", "ego_input_file"):
        if not str(dcfg[k]).endswith("_train.pkl"):
            raise SystemExit(f"{k} {dcfg[k]} 이 train 이 아니다")
    dcfg.work_dir = os.path.join("./work_dirs", "b2d_tsd_dump")
    ds = build_dataset(dcfg); infos = ds.data_infos
    want = teacher_tokens("train")
    tok_of = lambda i: f"{os.path.basename(infos[i]['folder'].rstrip('/'))}/{int(infos[i]['frame_idx']):05d}"  # noqa: E731
    kf = [i for i in range(len(infos)) if tok_of(i) in want]
    clips = []
    for i in kf:
        c = infos[i]["folder"]
        if not clips or clips[-1][0] != c:
            clips.append((c, []))
        clips[-1][1].append(i)
    idx = [i for k, (c, ii) in enumerate(clips) if k % a.clip_stride == 0 for i in ii]
    if a.max_samples:
        idx = idx[:a.max_samples]
    toks = [tok_of(i) for i in idx]; scen = [os.path.basename(infos[i]["folder"].rstrip("/")) for i in idx]
    print(f"[부분집합] 키프레임 흐름 {len(kf)} · 클립 {len(clips)} → stride {a.clip_stride}: 클립 {len(set(scen))} 키프레임 {len(idx)}", flush=True)
    gt_tab = FG.GeomTable("b2d")
    rows = FL.scene_shuffle_rows(scen, seed=0) if a.arm == "S" else np.arange(len(idx))
    if a.arm == "S" and any(scen[i] == scen[rows[i]] for i in range(len(idx))):
        raise RuntimeError("공여 클립이 같은 클립")
    os.makedirs(a.out, exist_ok=True)
    set_random_seed(0, deterministic=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load; torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, CKPT, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    head = model.module.head.onedecoder_head
    pd = head.plan_decoder
    at = [tuple(t) for t in pd.anchor_types]
    ref_g = at.index(tuple(pd.anchor_refer)); g2 = at.index(("temp", "2hz"))
    nA = int(head.plan_instance_bank.anchor.shape[0])
    per = nA // len(at)
    if per * len(at) != nA:
        raise RuntimeError(f"앵커 {nA} 가 군 {len(at)} 로 나뉘지 않음")
    groups = [(t[0], t[1], per) for t in at]
    TX = FG.plugin_module("plan_diffusion_teacher_ext")
    mode, refl, dirn = ARMS[a.arm]
    diff = head.plan_diffusion
    TX.TeacherSplattedPlanDiffusionExt.convert(diff, mode, tau_groups=groups, ego_lw=(float(pd.ego_size[0]), float(pd.ego_size[1])),
                                               teacher_reflect=refl, teacher_direction=dirn)
    diff.infer_seed = int(a.seed)                                   # §4.1: B2D 시드 = 추론 잡음 시드(모든 군 같게)
    diff._infer_noise_cache.clear(); diff._r2_cache.clear()
    rec = {}
    orig = pd.select

    def rec_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        rec.update(cls=cls_preds[ref_g][0, 0].detach().float().cpu().numpy().copy(),
                   reg2=reg_preds[g2][0, 0].detach().float().cpu().numpy().copy(),
                   boxes=data["gt_bboxes_3d"][0].detach().cpu().clone() if "gt_bboxes_3d" in data else None,
                   attr=data["gt_attr_labels"][0].detach().cpu().clone() if "gt_attr_labels" in data else None,
                   gt=data["gt_ego_fut_trajs_2hz"][0].detach().float().cpu().numpy().copy(),
                   gt_mask=data["gt_ego_fut_masks_2hz"][0].detach().float().cpu().numpy().copy())
        return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = rec_select
    devc = torch.device("cuda:0")
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    S = []; nd = dict(aligned=0.0, reflected=0.0, occ=0.0, n=0); t0 = time.time()
    for j, data in enumerate(loader):
        i = idx[j]; info = infos[i]; rec.clear()
        if mode == "teacher":
            diff.set_teacher_field(FG.to_torch(gt_tab.field([toks[rows[j]]], [abs(float(info["ego_vel"][0]))]), devc))
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        rb = r.get("img_bbox", r)
        if "reg2" not in rec:
            raise RuntimeError(f"색인 {i}: select 미호출")
        if mode == "teacher":
            if diff.teacher_diag is None:
                raise RuntimeError("교사 잡음 경로 미호출")
            for k in ("aligned", "reflected", "occ"):
                nd[k] += float(diff.teacher_diag[k].float().mean())
            nd["n"] += 1; diff.teacher_diag = None
        sel = int(np.argmax(rec["cls"]))
        plan = np.asarray(rb["plan_temp_2hz"], np.float32)
        if not np.array_equal(plan, rec["reg2"][sel]):
            raise RuntimeError(f"색인 {i}: plan_temp_2hz ≠ reg_temp_2hz[sel]")
        S.append(dict(idx=i, token=toks[j], scene=scen[j], sel=sel, plan=plan, reg2=rec["reg2"].astype(np.float32), gt=rec["gt"],
                      gt_mask=rec["gt_mask"], boxes=rec["boxes"], attr=rec["attr"]))
        if (j + 1) % 250 == 0:
            el = time.time() - t0
            print(f"[{a.arm} s{a.seed}] {j + 1}/{len(idx)} {el:.0f}s ({el / (j + 1):.3f}s/프레임) 진단 "
                  f"{ {k: round(v / max(nd['n'], 1), 4) for k, v in nd.items() if k != 'n'} }", flush=True)
    meta = dict(arm=a.arm, seed=a.seed, mode=mode, reflect=refl, direction=dirn, clip_stride=a.clip_stride, n=len(S), smoke=bool(a.max_samples),
                config=CONFIG, checkpoint=CKPT, tau_groups=[list(map(str, g)) for g in groups],
                diag_mean={k: v / max(nd["n"], 1) for k, v in nd.items() if k != "n"}, sec=time.time() - t0)
    torch.save(dict(samples=S, **meta), os.path.join(a.out, "dump.pt.tmp")); os.replace(os.path.join(a.out, "dump.pt.tmp"), os.path.join(a.out, "dump.pt"))
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%F %T") + "\n")
    print(f"[완료] {a.arm} s{a.seed} {len(S)} 키프레임 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
