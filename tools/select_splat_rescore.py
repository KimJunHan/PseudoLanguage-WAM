# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가) — 새 값은 train 분할에서만 고른다" — 새 파일.
"""(가) 선택적 점유 splatting rescore 의 두 새 값 σ_v(splat_sigma_v, m/s)·λ(splat_penalty) 를 **train 분할**에서 고른다(val 사용 금지).

단계
  dump   : 최종 모델(체크포인트)로 train 분할의 장면 부분집합을 평가와 같은 경로(tools/test.py 비분산 경로·배치 1·순서대로)로 추론하면서
           SparsePlanDecoder.select 에 들어가는 rescore 입력(정답 명령 그룹의 16 모드 원시 logit·누적 궤적, 검출 앵커·확신도, 모션 점수·누적 변위)을
           그대로 기록한다(rescore 는 계획 후처리라 시간 뱅크·다음 프레임에 영향이 없다 → 후보마다 다시 추론할 필요 없이 기록 입력으로 정확히 재현).
           확신도 < 0.15(rescore 문턱) 물체는 두 rescore 모두에서 영향이 0 이라 저장하지 않는다(상자: 1e6 으로 밀어냄, splat: 가중치 0 — 정확히 같음).
           부분집합 = 데이터셋 순서의 장면 중 scene_stride 번째마다 하나(장면 전체, 시간 순서 그대로). stride 는 계산량 선택(결과 정의 아님).
  select : CPU. 표본·모드마다 L2·충돌(tools/eval_nusc_planning.py 와 같은 함수·같은 자차 박스·같은 GT 미래 박스·GT 충돌 시점 제외)을 한 번 계산하고,
           후보마다 rescore 뒤 argmax 모드로 평가기와 같은 누적 평균 지표(L2 avg, obj_box_col avg)를 낸다.
           기준선 = 종전 상자 rescore(같은 기록 입력에 SparsePlanDecoder.rescore 를 그대로 적용; 기록 시 모델 출력 선택과 같은지 표본마다 검사).
           선택 규칙(결과를 보기 전에 고정): 상자 rescore 대비 L2 avg 와 obj_box_col avg 가 **둘 다 나빠지지 않는** 후보 중
           obj_box_col avg 최소 → 같으면 L2 avg 최소 → 같으면 작은 λ → 작은 σ_v. 그런 후보가 없으면 "box"(종전 rescore 유지)로 보고한다.
           후보 격자: σ_v ∈ {0, 0.5, 1, 2} m/s(정지 ~ 도심 속도 오차 규모), λ ∈ {0.25, 0.5, 1, 2, 4, 8, 16}(1 = 무충돌 확률 곱의 로그).
출력  : <out>/dump.pt, <out>/selection.json, <out>/cfg_options.txt(평가에 넘길 --cfg-options 항목 한 줄),
        <out>/checkpoint.txt(선택에 쓴 체크포인트 실제 경로 — 체인이 평가 체크포인트와 같은지 확인).
수정(2026-11-10): 검토 — select 는 --checkpoint 가 dump 의 체크포인트와 같아야 하고(실제 경로 비교), 스모크 dump(--max_samples)는 거부한다
        (--allow_smoke 는 도구 시험 전용, 결과에 smoke 표시). dump 는 이미 있는 dump.pt 가 다른 체크포인트면 멈춘다(덮어쓰기·재사용 없음).
사용  : CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=. python tools/select_splat_rescore.py dump <test_cfg> <ckpt> --out <dir> [--scene_stride 4]
        CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/select_splat_rescore.py select <test_cfg> --out <dir>
"""
import argparse
import functools
import importlib
import json
import os
import sys
import time

import numpy as np

SIGMA_V = [0.0, 0.5, 1.0, 2.0]
PENALTY = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
SCORE_THRESH = 0.15  # SparsePlanDecoder.rescore 기본 score_thresh(두 rescore 공통)


def parse():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    from mmcv import DictAction
    d = sub.add_parser("dump")
    d.add_argument("config"); d.add_argument("checkpoint"); d.add_argument("--out", required=True)
    d.add_argument("--scene_stride", type=int, default=4)
    d.add_argument("--max_samples", type=int, default=0, help=">0 이면 처음 N 표본(부분집합 순서)만 — 스모크 전용(selection 에 smoke 표시)")
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--cfg-options", nargs="+", action=DictAction, default=None)
    s = sub.add_parser("select")
    s.add_argument("config"); s.add_argument("--out", required=True)
    s.add_argument("--checkpoint", required=True, help="평가할 체크포인트(= dump 의 체크포인트여야 함)")  # 수정(2026-11-10): 검토
    s.add_argument("--allow_smoke", action="store_true", help="도구 시험 전용 — 스모크 dump 허용(체인에서 쓰지 않음)")
    return ap.parse_args()


def _setup(cfg_path, cfg_options=None):
    from mmcv import Config
    cfg = Config.fromfile(cfg_path)
    if cfg_options:
        cfg.merge_from_dict(cfg_options)
    if cfg.get("custom_imports", None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg["custom_imports"])
    importlib.import_module(os.path.dirname(cfg.plugin_dir).replace("/", "."))
    return cfg


def train_dataset(cfg):
    import copy
    from mmdet.datasets import build_dataset
    ds_cfg = copy.deepcopy(cfg.data.test)
    ds_cfg.test_mode = True
    ds_cfg.pop("samples_per_gpu", None)
    ds_cfg.ann_file = cfg.data.train.ann_file
    if not os.path.basename(ds_cfg.ann_file).endswith("_train.pkl"):
        raise SystemExit(f"ann_file {ds_cfg.ann_file} 이 train 분할이 아니다 — val 로 고르지 않는다")
    return build_dataset(ds_cfg)


def subset_indices(infos, stride):
    starts = [0] + [i for i in range(1, len(infos)) if infos[i]["scene_token"] != infos[i - 1]["scene_token"]] + [len(infos)]
    idx = []
    for k in range(0, len(starts) - 1, stride):
        idx.extend(range(starts[k], starts[k + 1]))
    return idx


def cmd_dump(a):
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    # 수정(2026-11-23): scripts/common.sh check_gpu 와 같은 규칙으로 맞춤(단일 GPU, GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만).
    #   종전에는 GPU1 만 허용해 GPU3 체인(가상 센서)이 11-23 15:32 에 여기서 멈췄다.
    #   #이전: if not (cvd == "1" or (cvd == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1")):
    if not (cvd and cvd.isdigit() and (cvd != "0" or os.environ.get("HIPAD_ALLOW_GPU0") == "1")):
        raise SystemExit("단일 GPU 지정 필요, GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만(scripts/common.sh 규칙)")
    import torch
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader
    from torch.utils.data import Subset
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, "dump.pt")
    if os.path.exists(outp):  # 수정(2026-11-10): 검토 — 같은 체크포인트·비스모크일 때만 재사용
        old = torch.load(outp, map_location="cpu", weights_only=False)
        # 수정(2026-11-11): scene_stride 도 같아야 재사용(이 값이 빠진 이전 기록은 다른 기록으로 보고 거부)
        if (os.path.realpath(old["checkpoint"]) != os.path.realpath(a.checkpoint) or old["smoke"] != bool(a.max_samples)
                or old.get("scene_stride") != a.scene_stride):
            raise SystemExit(f"{outp} 는 다른 체크포인트/설정({old['checkpoint']}, smoke={old['smoke']}, "
                             f"scene_stride={old.get('scene_stride')})의 기록 — 다른 --out 을 쓸 것")
        print(f"[완료] {outp} 이미 있음(같은 체크포인트)"); return
    cfg = _setup(a.config, a.cfg_options)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    ds = train_dataset(cfg)
    infos = ds.data_infos
    idx = subset_indices(infos, a.scene_stride)
    if a.max_samples > 0:
        idx = idx[:a.max_samples]
    set_random_seed(0, deterministic=False)
    from mmdet.models import build_detector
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
        keep = conf >= SCORE_THRESH
        rec.clear()
        rec.update(cls=cls_preds[gi][0, cmd].detach().float().cpu(), reg=reg_preds[gi][0, cmd].detach().float().cpu(),
                   conf=conf[keep].cpu(), anchors=det_output["prediction"][-1][0][keep].detach().float().cpu(),
                   mcls=motion_output["classification"][-1].sigmoid()[0][keep].detach().float().cpu(),
                   mreg=motion_output["prediction"][-1].cumsum(-2)[0][keep][..., :pd.ego_fut_ts, :].detach().float().cpu())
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
            raise RuntimeError(f"색인 {i}: select 가 불리지 않았다(검출·모션 출력 없음?) — 기록 불가")
        m = np.asarray(info["gt_ego_fut_masks"], np.float32)
        samples.append(dict(idx=i, token=info["token"], cmd_rec=dict(rec), plan=np.asarray(r["plan_temp_2hz"], np.float32),
                            rescore_mode=pd.rescore_mode,
                            gt=np.asarray(info["gt_ego_fut_trajs"], np.float32).cumsum(0)[:6, :2], gt_mask=m,
                            fut=ds._get_fut_boxes(i, info) if (m == 1).all() else None))
        rec.clear()
        if (j + 1) % 500 == 0:
            el = time.time() - t0
            print(f"[{j + 1}/{len(idx)}] {el:.0f}s ({el / (j + 1):.3f}s/표본)", flush=True)
    # 수정(2026-11-10): 검토 — 실제 경로
    # 수정(2026-11-11): 위 주석이 같은 줄 끝에 붙어 scene_stride 인자가 주석 처리됐다(select 가 KeyError 로 멈춤) — 인자를 주석 밖으로
    torch.save(dict(samples=samples, config=a.config, checkpoint=os.path.realpath(a.checkpoint), scene_stride=a.scene_stride,
                    smoke=bool(a.max_samples), n=len(samples), ann_file=ds.ann_file if hasattr(ds, "ann_file") else None),
               outp + ".tmp")
    os.replace(outp + ".tmp", outp)
    print(f"[완료] {outp}: 표본 {len(samples)} ({time.time() - t0:.0f}s)")


def cmd_select(a):
    import torch
    # 수정(2026-11-11): CPU 스레드 과다 구독 해소 — 기본(torch 64 스레드, 컨테이너 한도 60 코어; 실측 30~40 코어 사용)이면 표본마다 작은 텐서 연산의 스레드 동기화가 지배해
    #   조합 1개 ≈143 s 에 다른 학습의 CPU 를 잠식(NAVSIM 0.70→1.02 s/step). 8 스레드로 ≈15 s, 결과 동일(같은 기록에서 비교).
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "8")))
    from tools.eval_nusc_planning import single_coll
    cfg = _setup(a.config)
    from mmdet.models import build_detector
    dump = torch.load(os.path.join(a.out, "dump.pt"), map_location="cpu", weights_only=False)
    # 수정(2026-11-10): 검토 — 체크포인트 일치·스모크 거부
    if os.path.realpath(dump["checkpoint"]) != os.path.realpath(a.checkpoint):
        raise SystemExit(f"dump 체크포인트 {dump['checkpoint']} != --checkpoint {os.path.realpath(a.checkpoint)}")
    if dump["smoke"] and not a.allow_smoke:
        raise SystemExit("스모크 dump(--max_samples)로는 고르지 않는다")
    S = [s for s in dump["samples"] if s["fut"] is not None]   # 평가기와 같은 규칙: 미래 GT 불완전 표본 제외
    if not S:
        raise SystemExit("평가 가능한 표본이 없다")
    if any(s["rescore_mode"] != "box" for s in dump["samples"]):
        raise SystemExit("dump 는 rescore_mode=box 로 만들어야 한다(기준선 검사용)")
    pdcfg = dict(cfg.model.head.onedecoder_head.plan_decoder)
    pdcfg.update(rescore_mode="box", splat_sigma_v=None, splat_penalty=None)
    from mmdet.core.bbox.builder import BBOX_CODERS
    from mmcv.utils import build_from_cfg
    pd = build_from_cfg(pdcfg, BBOX_CODERS)
    T = 6
    # 표본·모드별 L2·충돌(GT 충돌 시점 제외) — eval_nusc_planning.main 과 같은 계산
    L2m, COLm = [], []
    for s in S:
        modes = s["cmd_rec"]["reg"][:, :T]                                 # (16, T, 2)
        gt = torch.as_tensor(s["gt"])
        gc = single_coll(gt, s["fut"])
        L2m.append(torch.sqrt(((modes - gt[None]) ** 2).sum(-1)))           # (16, T)
        COLm.append(torch.stack([(single_coll(modes[k].clone(), s["fut"]) & ~gc).float() for k in range(modes.shape[0])]))
    L2m = torch.stack(L2m); COLm = torch.stack(COLm)                       # (N, 16, T)

    def metrics(sel):
        ar = torch.arange(len(S))
        l2 = L2m[ar, sel].mean(0); col = COLm[ar, sel].mean(0)
        def cum(v):
            c = [float(v[:j + 1].mean()) for j in range(T)]
            return (c[1] + c[3] + c[5]) / 3
        return cum(l2), cum(col)

    def choose(fn):
        sel = []
        for s in S:
            r = s["cmd_rec"]
            if r["conf"].numel() == 0:
                sel.append(int(r["cls"].argmax())); continue
            c, _ = fn(r["cls"][None].clone(), r["reg"][None], r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None])
            sel.append(int(c[0].argmax()))
        return torch.tensor(sel)

    with torch.no_grad():
        box_sel = choose(lambda *x: pd.rescore(*x, ego_fut_mode=x[1].shape[1]))
        # 기록 검사: 오프라인 상자 rescore 선택 = 추론 때 모델 출력(plan_temp_2hz)
        mism = sum(int(np.abs(S[k]["cmd_rec"]["reg"][box_sel[k]].numpy() - S[k]["plan"]).max() > 1e-4) for k in range(len(S)))
        if mism:
            raise RuntimeError(f"오프라인 상자 rescore 선택이 추론 출력과 {mism} 표본에서 다르다 — 기록 위치 확인")
        raw_sel = torch.stack([s["cmd_rec"]["cls"].argmax() for s in S])
        base = metrics(box_sel)
        table = [dict(mode="box", L2=base[0], col=base[1]), dict(mode="none", L2=metrics(raw_sel)[0], col=metrics(raw_sel)[1])]
        for sv in SIGMA_V:
            for lam in PENALTY:
                sel = choose(lambda *x: pd.rescore_splat(*x, sigma_v=sv, penalty=lam))
                l2, col = metrics(sel)
                table.append(dict(mode="splat", sigma_v=sv, penalty=lam, L2=l2, col=col))
                print(f"σ_v {sv:4.2f} λ {lam:5.2f}: L2 {l2:.4f} col {100 * col:.4f}% (상자 {base[0]:.4f} / {100 * base[1]:.4f}%)", flush=True)
    feas = [t for t in table if t["mode"] == "splat" and t["L2"] <= base[0] and t["col"] <= base[1]]
    if feas:
        best = min(feas, key=lambda t: (t["col"], t["L2"], t["penalty"], t["sigma_v"]))
        choice = dict(rescore_mode="splat", splat_sigma_v=best["sigma_v"], splat_penalty=best["penalty"])
        opts = (f"model.head.onedecoder_head.plan_decoder.rescore_mode=splat "
                f"model.head.onedecoder_head.plan_decoder.splat_sigma_v={best['sigma_v']} "
                f"model.head.onedecoder_head.plan_decoder.splat_penalty={best['penalty']}")
    else:
        choice = dict(rescore_mode="box")
        opts = "model.head.onedecoder_head.plan_decoder.rescore_mode=box"
    out = dict(choice=choice, rule="상자 대비 L2·col 둘 다 나빠지지 않는 후보 중 col 최소 → L2 최소 → 작은 λ → 작은 σ_v; 없으면 box",
               n_eval=len(S), n_dump=dump["n"], smoke=dump["smoke"], split="train", scene_stride=dump["scene_stride"],
               checkpoint=dump["checkpoint"], config=dump["config"], table=table)
    json.dump(out, open(os.path.join(a.out, "selection.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(a.out, "cfg_options.txt"), "w").write(opts + "\n")
    open(os.path.join(a.out, "checkpoint.txt"), "w").write(os.path.realpath(a.checkpoint) + "\n")  # 수정(2026-11-10): 검토
    print("선택:", json.dumps(choice, ensure_ascii=False), "| --cfg-options", opts)


if __name__ == "__main__":
    sys.path.insert(0, ".")
    a = parse()
    cmd_dump(a) if a.cmd == "dump" else cmd_select(a)
