# 수정(2026-12-03): 새 파일 — 장면 경계 초기화 규약 재기준(사용자 16:4x 승인) 판. tools/nusc_teacher_rerank/dump_full.py 사본이며 다른 점:
#   (a) config 가 reset_bank_on_scene_change=True 여야 한다(단언). (b) GPU 제한: GPU1 금지, GPU0 은 HIPAD_ALLOW_GPU0=1.
#   (c) train 검사 기준 = 같은 규약의 splat 선택 기록(select_splat_rescore dump, scene_stride 4, --ref_splat). 장면 초기화로 부분집합 실행과
#       전수 실행의 이력이 같아지므로 모든 검사 표본(첫 장면만이 아님)에서 cls·reg ≤ 1e-4 를 단언한다(종전의 장면 위치 진단 예외 없음).
#       기준 기록에 계획 질의 feat 가 없어 feat 는 비교하지 않는다. (d) 같은 순전파의 예측 지도(vectors·scores·labels)를
#       selstack 지도 기록 형식(adapters/dump_nusc_map.py save 와 같은 키)으로 --map_out 에 저장한다(지도 재추론 패스 생략, 출력 동일).
# 신규(2026-12-01): 교사 토큰 계획 모드 재선택 머리(문서 docs/teacher_linked_splat_meanflow_20261201.md §7.4) — 계획 질의 전수 기록.
#   tools/navsim/teacher_splat_mf/dump_nusc_planq.py(§7.2, stride 4 부분집합)와 tools/select_splat_rescore.py dump 를 합친 판:
#   train 전체(28,130) 또는 val 전체(6,019)를 평가와 같은 경로(비분산·배치 1·순서대로, 결정적 커널, cudnn_benchmark=False)로 추론하면서
#   SparsePlanDecoder.select 입력(정답 명령 그룹 16 모드 cls·reg, 검출 앵커·확신도 ≥ 0.15, 모션 점수·누적 변위)과
#   plan_cls_branch 마지막 호출 입력(계획 질의 16 × 256, fp16)을 기록한다. 기존 소스 무수정(hook·select 감싸기만) — 모델 출력은 바뀌지 않는다.
#   rescore 는 배포 설정(시드별 train 선택 splat σ_v·λ = eval_prevfinal_m{s}_ema_det_sel/splat_rescore_trainsel/cfg_options.txt)으로 둔다.
#   단언(어긋나면 멈춤, 건너뛰지 않음):
#     (1) hook cls 의 [명령] 16 개 = select 에 들어간 temp 2hz cls (1e-5)
#     (2) train: stride 4 부분집합 표본은 §7.2 기록 planq.npz 와 cls·reg·feat16 최대 차 ≤ 1e-4 (전수 추론이 부분집합 추론을 재현)
#     (3) val: 모델 출력 plan_temp_2hz = 배포 평가 results.pkl(eval_prevfinal_m{s}_ema_det_sel) 의 같은 값(≤ 1e-4)
#   산출 <out>/dump.pt: samples[...] (idx, token, scene, cmd, cls, reg, feat16, conf, anchors, mcls, mreg, plan, gt, gt_mask, fut), 메타.
#   사용: CUDA_VISIBLE_DEVICES=2 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/nusc_teacher_rerank/dump_full.py <cfg> <ckpt> --split train|val \
#         --seed_dir results/eval_prevfinal_m<s>_ema_det_sel --out <dir> [--planq results/teacher_splat_mf_20261201/nusc_planq_s<s>/planq.npz] [--max_samples N]
import argparse
import functools
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from tools.select_splat_rescore import SCORE_THRESH, _setup, train_dataset  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("checkpoint")
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--seed_dir", required=True, help="eval_prevfinal_m<s>_ema_det_sel (배포 rescore 설정·val results.pkl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref_splat", default=None, help="train 검사용: 같은 규약 splat 선택 기록 dump.pt(scene_stride 4)")
    ap.add_argument("--map_out", required=True, help="예측 지도 npz 출력(selstack nusc_map 형식)")
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    _cv = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not _cv.isdigit() or _cv == "1" or (_cv == "0" and os.environ.get("HIPAD_ALLOW_GPU0") != "1"):
        raise SystemExit("단일 GPU, GPU1 금지, GPU0 은 HIPAD_ALLOW_GPU0=1")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(배포 평가 재현)")
    if a.split == "train" and not a.ref_splat:
        raise SystemExit("train 은 --ref_splat 검사 기록이 필요")
    import torch
    torch.backends.cudnn.benchmark = False
    from mmcv import DictAction  # noqa: F401
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector
    from torch.utils.data import Subset

    sel_dir = os.path.join(a.seed_dir, "splat_rescore_trainsel")
    if os.path.realpath(open(os.path.join(sel_dir, "checkpoint.txt")).read().strip()) != os.path.realpath(a.checkpoint):
        raise SystemExit("배포 선택 기록과 체크포인트가 다르다")
    opts = {}
    for kv in open(os.path.join(sel_dir, "cfg_options.txt")).read().split():
        k, v = kv.split("=", 1)
        opts[k] = v if v in ("splat", "box") else float(v)
    opts["cudnn_benchmark"] = False
    cfg = _setup(a.config, opts)
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    if not cfg.model.get("reset_bank_on_scene_change", False):
        raise SystemExit("장면 경계 초기화 규약 config 가 아니다(reset_bank_on_scene_change=True 필요)")
    if a.split == "train":
        ds = train_dataset(cfg)
    else:
        import copy
        dcfg = copy.deepcopy(cfg.data.test); dcfg.test_mode = True; dcfg.pop("samples_per_gpu", None)
        if not os.path.basename(dcfg.ann_file).endswith("_val.pkl"):
            raise SystemExit(f"val ann_file 아님: {dcfg.ann_file}")
        ds = build_dataset(dcfg)
    infos = ds.data_infos
    idx = list(range(len(infos)))
    if a.max_samples:
        idx = idx[:a.max_samples]
    os.makedirs(a.out, exist_ok=True)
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
    if pd.rescore_mode != opts["model.head.onedecoder_head.plan_decoder.rescore_mode"]:
        raise SystemExit("rescore 설정이 반영되지 않았다")
    gi = [tuple(t) for t in pd.anchor_types].index(("temp", "2hz"))
    cap, rec, names = {}, {}, []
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
        conf = det_output["classification"][-1].sigmoid().max(dim=-1).values[0].float()
        keep = conf >= SCORE_THRESH
        rec.update(cmd=cmd, ncmd=int(cls_preds[gi].shape[1]),
                   cls=cls_preds[gi][0, cmd].detach().float().cpu(), reg=reg_preds[gi][0, cmd].detach().float().cpu(),
                   conf=conf[keep].cpu(), anchors=det_output["prediction"][-1][0][keep].detach().float().cpu(),
                   mcls=motion_output["classification"][-1].sigmoid()[0][keep].detach().float().cpu(),
                   mreg=motion_output["prediction"][-1].cumsum(-2)[0][keep][..., :pd.ego_fut_ts, :].detach().float().cpu())
        rec["feat"], rec["hcls"] = cap["feat"].copy(), cap["cls"].copy()
        return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = rec_select

    # 검사 자료
    ref_q = None
    if a.split == "train":
        q = torch.load(a.ref_splat, map_location="cpu", weights_only=False)
        if bool(q["smoke"]) or os.path.realpath(q["checkpoint"]) != os.path.realpath(a.checkpoint):
            raise SystemExit("splat 검사 기록이 스모크이거나 체크포인트가 다르다")
        ref_q = {int(x["idx"]): k for k, x in enumerate(q["samples"])}
        q_tok = [x["token"] for x in q["samples"]]
        q_cls = [x["cmd_rec"]["cls"].numpy() for x in q["samples"]]
        q_reg = [x["cmd_rec"]["reg"][:, :6].numpy() for x in q["samples"]]
    else:
        _tl = torch.load; torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
        try:
            res = pickle.load(open(os.path.join(a.seed_dir, "results.pkl"), "rb"))
        finally:
            torch.load = _tl
        if len(res) != len(infos):
            raise RuntimeError(f"results.pkl 길이 {len(res)} ≠ val {len(infos)}")

    # 부분집합 장면 번호(0 = 첫 장면)·장면 안 위치 — planq 비교 진단용
    scene_pos, sc_k, pos_k = {}, -1, 0
    for i2 in range(len(infos)):
        if i2 == 0 or infos[i2]["scene_token"] != infos[i2 - 1]["scene_token"]:
            sc_k += 1; pos_k = 0
        scene_pos[i2] = (sc_k, pos_k); pos_k += 1
    diag = {}
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    samples = []
    MV = np.zeros((len(idx), 100, 20, 2), np.float32); MS = np.zeros((len(idx), 100), np.float32); ML = np.full((len(idx), 100), -1, np.int16)
    md = dict(cls=0.0, reg=0.0, feat=0.0, plan=0.0); n_ref = 0
    t0 = time.time()
    for j, data in enumerate(loader):
        i = idx[j]; info = infos[i]; cap.clear(); rec.clear()
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        r = r.get("img_bbox", r)
        if "feat" not in rec:
            raise RuntimeError(f"색인 {i}: select/hook 미호출")
        feat, hcls = rec["feat"][0], rec["hcls"][0]
        if feat.shape[0] != rec["ncmd"] * 16 or hcls.shape[-1] != 1:
            raise RuntimeError(f"질의 모양 {feat.shape} / hook cls {hcls.shape}")
        hc = hcls[..., 0].reshape(rec["ncmd"], 16)[rec["cmd"]]
        if not np.allclose(hc, rec["cls"].numpy(), atol=1e-5, rtol=0):
            raise RuntimeError(f"색인 {i}: hook cls ≠ select cls")
        f16 = feat.reshape(rec["ncmd"], 16, -1)[rec["cmd"]].astype(np.float16)
        plan = np.asarray(r["plan_temp_2hz"], np.float32)
        if ref_q is not None and i in ref_q:
            k = ref_q[i]
            if str(q_tok[k]) != info["token"]:
                raise RuntimeError("planq token 불일치")
            dd = (float(np.abs(q_cls[k] - rec["cls"].numpy()).max()), float(np.abs(q_reg[k] - rec["reg"][:, :6].numpy()).max()), 0.0)
            # 수정(2026-12-01): 19:14 첫 실행이 색인 159(부분집합 둘째 장면 첫 프레임)에서 멈춤 — 원인: nuScenes config 는 장면 경계 뱅크 초기화가 꺼져 있어
            #   (reset_bank_on_scene_change 없음) 직전 장면 상태가 다음 장면 출력에 남는다. 부분집합 기록(§7.2)은 직전 장면이 전수 순서와 다르다
            #   (장면 0 → 4 대 장면 3 → 4) → 그 기록은 첫 장면(직전 장면 없음, 두 실행의 이력 동일)에서만 재현 기준이 된다.
            #   첫 장면은 그대로 단언하고, 나머지는 장면 안 위치별 최대 차를 진단으로 기록·보고한다(배포 평가 재현은 val results.pkl 단언이 맡음).
            md["cls"] = max(md["cls"], dd[0]); md["reg"] = max(md["reg"], dd[1])   # 수정: 장면 초기화 규약 — 모든 검사 표본 단언
            n_ref += 1
        if a.split == "val":
            rr = res[i].get("img_bbox", res[i])
            md["plan"] = max(md["plan"], float(np.abs(np.asarray(rr["plan_temp_2hz"], np.float32) - plan).max()))
            n_ref += 1
        if md["cls"] > 1e-4 or md["reg"] > 1e-4 or md["feat"] > 1e-2 or md["plan"] > 1e-4:
            raise RuntimeError(f"색인 {i}: 검사 기록과 다름 {md} — 재현 조건 위반")
        _v = np.asarray(r["vectors"], np.float32); _m = len(_v)
        MV[j, :_m] = _v; MS[j, :_m] = np.asarray(r["scores"]); ML[j, :_m] = np.asarray(r["labels"])
        m = np.asarray(info["gt_ego_fut_masks"], np.float32)
        samples.append(dict(idx=i, token=info["token"], scene=info["scene_token"], cmd=rec["cmd"],
                            cls=rec["cls"], reg=rec["reg"][:, :6].clone(), feat16=f16, conf=rec["conf"], anchors=rec["anchors"],
                            mcls=rec["mcls"], mreg=rec["mreg"], plan=plan,
                            gt=np.asarray(info["gt_ego_fut_trajs"], np.float32).cumsum(0)[:6, :2], gt_mask=m,
                            fut=ds._get_fut_boxes(i, info) if (m == 1).all() else None))
        if (j + 1) % 1000 == 0:
            el = time.time() - t0
            print(f"[{j + 1}/{len(idx)}] {el:.0f}s ({el / (j + 1):.3f}s/표본) 검사 {n_ref} 최대 차 {md} 진단(장면 안 위치별 cls,reg,feat) {diag}", flush=True)
    if a.split == "train" and not a.max_samples and n_ref != len(ref_q):
        raise RuntimeError(f"planq 검사 표본 {n_ref} ≠ {len(ref_q)}")
    meta = dict(split=a.split, config=a.config, checkpoint=os.path.realpath(a.checkpoint), cfg_options=opts, n=len(samples),
                smoke=bool(a.max_samples), n_checked=n_ref, maxdiff=md, planq_diag_by_pos={str(k): v for k, v in sorted(diag.items())}, hooked=names, seed_dir=a.seed_dir)
    os.makedirs(os.path.dirname(a.map_out), exist_ok=True)
    np.savez(a.map_out + ".tmp.npz", tokens=np.array([x["token"] for x in samples]), map_pts=MV, map_scores=MS, map_labels=ML,
             meta=json.dumps(dict(source="dump_full_reset(같은 순전파)", checkpoint=os.path.realpath(a.checkpoint), config=a.config,
                                  cfg_options=opts, n=len(samples), split=a.split)))
    os.replace(a.map_out + ".tmp.npz", a.map_out)
    torch.save(dict(samples=samples, **meta), os.path.join(a.out, "dump.pt.tmp"))
    os.replace(os.path.join(a.out, "dump.pt.tmp"), os.path.join(a.out, "dump.pt"))
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[완료] {len(samples)} 표본 {time.time() - t0:.0f}s 검사 {n_ref} 최대 차 {md} 진단 {diag}", flush=True)


if __name__ == "__main__":
    main()
