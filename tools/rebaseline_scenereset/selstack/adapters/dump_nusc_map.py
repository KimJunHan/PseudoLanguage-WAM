# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02 18:3x): 데이터셋 공통 선택 스택 — nuScenes 예측 지도 기록(사용자 18:2x 승인: nuScenes 스택 특징 묶음을 NAVSIM 과 같게(ag + map + lang)).
#   tools/nusc_teacher_rerank/dump_full.py 의 사본 판(원본 무수정). 같은 설정·같은 순서(비분산·배치 1·결정적 커널)로 다시 추론하면서
#   모델 자체 예측 지도(results 의 vectors (100,20,2) 라이다 좌표 m, scores, labels: 0 ped_crossing·1 divider·2 boundary)만 기록한다.
#   단언(어긋나면 멈춤, 건너뛰지 않음): 표본마다 select 입력 cls·reg 와 출력 plan_temp_2hz 가 기존 전수 기록 dump_s{s}_{split}/dump.pt 와 ≤ 1e-4
#   → 지도가 기존 후보·검출 기록과 같은 추론 실행의 출력임을 보장.
#   val 은 GPU 불필요: 배포 평가 results.pkl 에 vectors 가 이미 있고 기존 val dump 가 그 results.pkl 과 plan 최대 차 0 으로 검증됨 → --from_results.
#   사용: CUDA_VISIBLE_DEVICES=<0|2|3> HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/selstack/adapters/dump_nusc_map.py --seed 0 --split train
#         python tools/selstack/adapters/dump_nusc_map.py --seed 0 --split val --from_results
import argparse
import functools
import json
import os
import pickle  # 신뢰 자료: 저장소 자체 산출(results.pkl)
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, ROOT)
RR = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/rerank")
OUT = os.path.join(ROOT, "results/rebaseline_scenereset_20261203/selstack/nusc_map")
NV = 100


def save(out, toks, V, S, Lb, meta):
    os.makedirs(OUT, exist_ok=True)
    np.savez(out + ".tmp.npz", tokens=np.array(toks), map_pts=V, map_scores=S, map_labels=Lb, meta=json.dumps(meta))
    os.replace(out + ".tmp.npz", out)


def from_results(seed, split):
    import torch
    ref = torch.load(os.path.join(RR, f"dump_s{seed}_{split}", "dump.pt"), map_location="cpu", weights_only=False)
    if ref["maxdiff"]["plan"] != 0.0 or ref["n_checked"] != ref["n"]:
        raise RuntimeError("기존 val dump 가 results.pkl 과 완전 일치로 검증되지 않았다")
    _tl = torch.load; torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
    try:
        res = pickle.load(open(os.path.join(ROOT, ref["seed_dir"], "results.pkl"), "rb"))
    finally:
        torch.load = _tl
    S_ = ref["samples"]; n = len(S_)
    if len(res) != n:
        raise RuntimeError("results.pkl 길이 불일치")
    V = np.zeros((n, NV, 20, 2), np.float32); S = np.zeros((n, NV), np.float32); Lb = np.full((n, NV), -1, np.int16)
    mx = 0.0
    for i, s in enumerate(S_):
        r = res[s["idx"]].get("img_bbox", res[s["idx"]])
        mx = max(mx, float(np.abs(np.asarray(r["plan_temp_2hz"], np.float32) - s["plan"]).max()))
        v = np.asarray(r["vectors"], np.float32); m = len(v)
        V[i, :m] = v; S[i, :m] = np.asarray(r["scores"]); Lb[i, :m] = np.asarray(r["labels"])
    if mx > 1e-4:
        raise RuntimeError(f"results.pkl plan ≠ dump plan ({mx})")
    save(os.path.join(OUT, f"map_s{seed}_{split}.npz"), [s["token"] for s in S_], V, S, Lb,
         dict(source="results.pkl", seed_dir=ref["seed_dir"], checkpoint=ref["checkpoint"], plan_maxdiff=mx, n=n))
    print(f"[map] s{seed} {split} results.pkl → {n} 표본, plan 최대 차 {mx}", flush=True)


def infer(seed, split, workers):
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if vis in ("", "1") or "1" in vis.split(","):
        raise SystemExit("GPU1 사용 금지 — CUDA_VISIBLE_DEVICES 를 0/2/3 중 하나로")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(기존 기록 재현)")
    import torch
    torch.backends.cudnn.benchmark = False
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader
    from mmdet.models import build_detector
    from tools.select_splat_rescore import _setup, train_dataset
    ref = torch.load(os.path.join(RR, f"dump_s{seed}_{split}", "dump.pt"), map_location="cpu", weights_only=False)
    if ref["smoke"] or ref["split"] != "train":
        raise SystemExit("기존 train 전수 기록이 아니다")
    S_ = ref["samples"]
    opts = dict(ref["cfg_options"])
    cfg = _setup(ref["config"], opts)
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    ds = train_dataset(cfg)
    infos = ds.data_infos
    if len(infos) != len(S_) or any(infos[s["idx"]]["token"] != s["token"] for s in S_) or [s["idx"] for s in S_] != list(range(len(infos))):
        raise RuntimeError("데이터 순서가 기존 기록과 다르다")
    set_random_seed(0, deterministic=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load; torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, ref["checkpoint"], map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    pd = model.module.head.onedecoder_head.plan_decoder
    gi = [tuple(t) for t in pd.anchor_types].index(("temp", "2hz"))
    rec = {}
    orig = pd.select

    def rec_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        cmd = int(data["gt_ego_fut_cmd"].argmax(dim=-1)[0]) if cls_preds[gi].shape[1] > 1 else 0
        rec.update(cls=cls_preds[gi][0, cmd].detach().float().cpu().numpy(), reg=reg_preds[gi][0, cmd][:, :6].detach().float().cpu().numpy())
        return orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = rec_select
    n = len(S_)
    V = np.zeros((n, NV, 20, 2), np.float32); S = np.zeros((n, NV), np.float32); Lb = np.full((n, NV), -1, np.int16)
    loader = build_dataloader(ds, samples_per_gpu=1, workers_per_gpu=workers, dist=False, shuffle=False)
    md = dict(cls=0.0, reg=0.0, plan=0.0)
    t0 = time.time()
    for j, data in enumerate(loader):
        rec.clear()
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        r = r.get("img_bbox", r)
        s = S_[j]
        md["cls"] = max(md["cls"], float(np.abs(rec["cls"] - s["cls"].numpy()).max()))
        md["reg"] = max(md["reg"], float(np.abs(rec["reg"] - s["reg"].numpy()).max()))
        md["plan"] = max(md["plan"], float(np.abs(np.asarray(r["plan_temp_2hz"], np.float32) - s["plan"]).max()))
        if max(md.values()) > 1e-4:
            raise RuntimeError(f"색인 {j}: 기존 기록과 다름 {md} — 재현 조건 위반")
        v = np.asarray(r["vectors"], np.float32); m = len(v)
        V[j, :m] = v; S[j, :m] = np.asarray(r["scores"]); Lb[j, :m] = np.asarray(r["labels"])
        if (j + 1) % 1000 == 0:
            el = time.time() - t0
            print(f"[{j + 1}/{n}] {el:.0f}s ({el / (j + 1):.3f}s/표본) 최대 차 {md}", flush=True)
    if j + 1 != n:
        raise RuntimeError("표본 수 불일치")
    save(os.path.join(OUT, f"map_s{seed}_{split}.npz"), [s["token"] for s in S_], V, S, Lb,
         dict(source="inference", checkpoint=ref["checkpoint"], config=ref["config"], cfg_options=opts, maxdiff_vs_dump=md, n=n,
              gpu=os.environ.get("CUDA_VISIBLE_DEVICES")))
    print(f"[완료] s{seed} {split} {n} 표본 {time.time() - t0:.0f}s 최대 차 {md}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--from_results", action="store_true"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.from_results:
        if a.split != "val":
            raise SystemExit("--from_results 는 val 만")
        from_results(a.seed, a.split)
    else:
        infer(a.seed, a.split, a.workers)
