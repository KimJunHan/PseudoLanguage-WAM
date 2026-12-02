# 신규(2026-12-02): B2D 교사 재선택 머리 — 행동 머리 기록(results/b2d_action_head_20261202, dump_b2d.py)에 없는 최소 추가 필드 기록(GPU2, 추론만).
"""행동 머리 기록에는 4 묶음(temp_5hz·spat_2m·temp_2hz·spat_5m) 궤적·cls·계획 질의 feat 가 있지만, 폐쇄 루프 정지 기제와 PID 종방향 입력을 재현할
  속도 묶음 6 개(speed 5hz/2hz × 구간 3)와 rescore 입력(검출·운동 예측)이 없다. 이 스크립트는 그것만 더 기록한다(feat 등은 행동 머리 기록을 재사용).
기록(키프레임마다): token, idx, reg_all (10, M, 6, 2) 전 묶음 누적 궤적(select 진입 시점), cls_all (10, M) select 전 점수,
  det (A, 11)·conf (A,)·mcls (A, K)·mreg (A, K, T, 2 누적) — 검출 확신도 ≥ 0.15 만(rescore 가 나머지를 1e6 으로 밀어 무시),
  allcol_dep (bool, rescore_speed 실제 all_col), plan_speed_5hz (출력 PID 종방향 입력), sel(배포 모드).
배포 평가와 같은 경로: tools/nusc_action_head/dump_b2d.py 와 같은 config·ckpt·순서·결정성(HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark False, seed 0).
  val = 전 프레임 순차(results.pkl plan_temp_2hz·plan_spat_2m 비트 동일 단언), train = --kf_shard k/3(행동 머리 기록과 같은 분할 함수).
단언(어긋나면 멈춤): (1) 기록한 reg_all[temp_2hz][sel] = 출력 plan_temp_2hz (2) 오프라인 rescore_speed_offline(배포 모드) = 실제 all_col·plan_speed_5hz 비트 동일
  (3) val 비트 동일. 행동 머리 기록과의 교차 대조(같은 token 의 reg temp_2hz·cls 동일)는 prep_rerank_b2d.py 에서.
사용: CUDA_VISIBLE_DEVICES=2 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/b2d_teacher_rerank/dump_rerank_b2d.py --split val|train --out D [--kf_shard k/3] [--max_samples N]
"""
import argparse
import copy
import functools
import json
import os
import pickle  # 신뢰 자료: 저장소 자체 평가 산출 results.pkl
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "tools", "nusc_action_head"))
import dump_b2d as DB  # noqa: E402  (상수·clip_starts·teacher_tokens 재사용, 실행 중 파일이라 읽기만)
from common_b2d import SCORE_THRESH, rescore_speed_offline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max_samples", type=int, default=0); ap.add_argument("--kf_shard", default="")
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--chunk", type=int, default=4000)
    a = ap.parse_args()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not (cvd.isdigit() and cvd != "1" and (cvd != "0" or os.environ.get("HIPAD_ALLOW_GPU0") == "1")):
        raise SystemExit("단일 GPU(2 = B2D 전용, 0 은 HIPAD_ALLOW_GPU0=1) — GPU1(B2D CARLA) 금지")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(배포 평가 재현)")
    if a.kf_shard and a.split != "train":
        raise SystemExit("--kf_shard 는 train 만")
    import torch
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector
    from torch.utils.data import Subset
    from tools.select_splat_rescore import _setup

    cfg = _setup(DB.CONFIG, {"cudnn_benchmark": False}); torch.backends.cudnn.benchmark = False
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    dcfg = copy.deepcopy(cfg.data.test); dcfg.test_mode = True; dcfg.pop("samples_per_gpu", None)
    if a.split == "train":
        dcfg.ann_file = cfg.data.train.ann_file; dcfg.ego_input_file = DB.EGO_IN.format("train")
    for k in ("ann_file", "ego_input_file"):
        if not str(dcfg[k]).endswith(f"_{a.split}.pkl"):
            raise SystemExit(f"{k} {dcfg[k]} 이 {a.split} 분할이 아니다")
    dcfg.work_dir = "./work_dirs/b2d_rerank_dump"
    ds = build_dataset(dcfg); infos = ds.data_infos
    want = DB.teacher_tokens(a.split)
    tok_of = lambda i: f"{os.path.basename(infos[i]['folder'].rstrip('/'))}/{int(infos[i]['frame_idx']):05d}"
    idx = list(range(len(infos)))
    if a.kf_shard:   # dump_b2d.py --kf_shard 와 같은 식(같은 키프레임 흐름·같은 분할)
        k, nsh = (int(v) for v in a.kf_shard.split("/"))
        kf = [i for i in range(len(infos)) if tok_of(i) in want]
        cs = [0] + [j for j in range(1, len(kf)) if infos[kf[j]]["folder"] != infos[kf[j - 1]]["folder"]] + [len(kf)]
        cuts = [0] + [min(cs, key=lambda c: abs(c - len(kf) * q / nsh)) for q in range(1, nsh)] + [len(kf)]
        idx = kf[cuts[k]:cuts[k + 1]]
    if a.max_samples:
        idx = idx[:a.max_samples]
    os.makedirs(a.out, exist_ok=True)
    set_random_seed(0, deterministic=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load; torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, DB.CKPT, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    pd = model.module.head.onedecoder_head.plan_decoder
    at = [tuple(t) for t in pd.anchor_types]
    if pd.ego_fut_cmd != 1 or pd.rescore_mode != "box" or tuple(pd.speed_refer) != ("temp", "5hz") or pd.adapt_status:
        raise SystemExit("B2D 가정 위반(ego_fut_cmd 1, box rescore, speed_refer temp 5hz, adapt_status False)")
    sp5 = [i for i, t in enumerate(at) if t[0] == "speed" and t[1] == "5hz"]
    meta_pd = dict(rescore_ego_offset=float(pd.rescore_ego_offset), ego_size=list(pd.ego_size), ego_start_yaw=float(pd.ego_start_yaw),
                   ego_fut_ts=int(pd.ego_fut_ts), ego_fut_mode=int(pd.ego_fut_mode), anchor_types=[list(map(str, t)) for t in at], speed5_idx=sp5)
    rec = {}
    orig_sel, orig_rs, orig_rsp = pd.select, pd.rescore, pd.rescore_speed

    def rec_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        rec["cls_all"] = np.stack([c[0, 0].detach().float().cpu().numpy() for c in cls_preds])
        rec["reg_all"] = np.stack([r[0, 0].detach().float().cpu().numpy() for r in reg_preds])
        conf = det_output["classification"][-1].sigmoid().max(dim=-1).values[0]
        keep = (conf >= SCORE_THRESH).nonzero()[:, 0]
        rec["det"] = det_output["prediction"][-1][0, keep].detach().float().cpu().numpy()
        rec["conf"] = conf[keep].detach().float().cpu().numpy()
        rec["mcls"] = motion_output["classification"][-1].sigmoid()[0, keep].detach().float().cpu().numpy()
        rec["mreg"] = motion_output["prediction"][-1].cumsum(-2)[0, keep].detach().float().cpu().numpy()
        return orig_sel(ego_output, det_output, motion_output, cls_preds, reg_preds, data)

    def rec_rescore_speed(*args, **kw):
        rec["in_speed"] = True
        try:
            return orig_rsp(*args, **kw)
        finally:
            rec["in_speed"] = False

    def rec_rescore(*args, **kw):
        o = orig_rs(*args, **kw)
        if rec.get("in_speed"):
            rec["allcol_dep"] = bool(o[1][0])
        return o
    pd.select, pd.rescore, pd.rescore_speed = rec_select, rec_rescore, rec_rescore_speed

    res_ref = None
    if a.split == "val" and not a.kf_shard:
        _tl = torch.load; torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
        try:
            res_ref = pickle.load(open(os.path.join(ROOT, DB.REF), "rb"))
        finally:
            torch.load = _tl
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    t2 = at.index(("temp", "2hz")); ref = at.index(tuple(pd.anchor_refer))
    buf, part, n_kf, n_chk = [], 0, 0, 0
    t0 = time.time()
    for j, data in enumerate(loader):
        i = idx[j]; rec.clear()
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        rb = r.get("img_bbox", r)
        sel = int(np.argmax(rec["cls_all"][ref]))
        pt2 = np.asarray(rb["plan_temp_2hz"], np.float32); ps5 = np.asarray(rb["plan_speed_5hz"], np.float32)
        if not np.array_equal(pt2, rec["reg_all"][t2, sel]):
            raise RuntimeError(f"{i}: plan_temp_2hz ≠ reg_all[temp_2hz][sel]")
        if "allcol_dep" not in rec:
            raise RuntimeError(f"{i}: rescore_speed 미호출")
        ac, drv = rescore_speed_offline(meta_pd, rec["reg_all"][sp5], rec["cls_all"][sp5], rec["det"], rec["conf"], rec["mcls"], rec["mreg"], modes=[sel])
        if bool(ac[0]) != rec["allcol_dep"] or not np.array_equal(drv[0], ps5):
            raise RuntimeError(f"{i}: 오프라인 rescore_speed 재현 불일치(all_col {ac[0]} vs {rec['allcol_dep']}, 최대 차 {np.abs(drv[0] - ps5).max()})")
        if res_ref is not None:
            rr = res_ref[i].get("img_bbox", res_ref[i])
            for k in ("plan_temp_2hz", "plan_spat_2m"):
                if not np.array_equal(np.asarray(rr[k], np.float32), np.asarray(rb[k], np.float32)):
                    raise RuntimeError(f"{i}: {k} 가 배포 results.pkl 과 비트 동일하지 않다")
            n_chk += 1
        tok = tok_of(i)
        if tok in want:
            buf.append(dict(idx=i, token=tok, sel=sel, reg_all=rec["reg_all"].astype(np.float32), cls_all=rec["cls_all"].astype(np.float32),
                            det=rec["det"], conf=rec["conf"], mcls=rec["mcls"], mreg=rec["mreg"],
                            allcol_dep=rec["allcol_dep"], plan_speed_5hz=ps5))
            n_kf += 1
            if len(buf) >= a.chunk:
                p = os.path.join(a.out, f"part_{part:03d}.pt"); torch.save(buf, p + ".tmp"); os.replace(p + ".tmp", p); part += 1; buf = []
        if (j + 1) % 1000 == 0:
            el = time.time() - t0
            print(f"[{j + 1}/{len(idx)}] {el:.0f}s ({el / (j + 1):.3f}s/프레임) 키프레임 {n_kf} val 비트 검사 {n_chk}", flush=True)
    if buf:
        p = os.path.join(a.out, f"part_{part:03d}.pt"); torch.save(buf, p + ".tmp"); os.replace(p + ".tmp", p); part += 1
    json.dump(dict(split=a.split, kf_shard=a.kf_shard, smoke=bool(a.max_samples), n_frames=len(idx), n_keyframes=n_kf, n_parts=part,
                   n_bitexact_vs_results_pkl=n_chk, pd=meta_pd, config=DB.CONFIG, checkpoint=os.path.realpath(DB.CKPT),
                   time=time.strftime("%F %T"), sec=time.time() - t0), open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%F %T") + "\n")
    print(f"[완료] 프레임 {len(idx)} 키프레임 {n_kf} val 비트 동일 {n_chk} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
