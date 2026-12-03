# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02): 선택 스택 B2D 기록 — tools/nusc_action_head/dump_b2d.py(무수정, 다른 에이전트 실행 중) 사본 + 체크포인트 인자화 + 모델 예측 검출·운동 기록(④ 에이전트 기하).
# 원본 머리말: 행동 머리 B2D — 배포 학생(GRPO full_s0 EMA) 계획 질의 전수 기록(docs/nusc_action_head_20261202.md §2 B2D 열 "256-d 기록 없음 → hook").
"""tools/nusc_teacher_rerank/dump_full.py(nuScenes)의 B2D 판. 기존 소스 무수정(forward hook·select 감싸기만, 모델 출력 불변).
배포 평가와 같은 경로: tools/test.py 와 같은 비분산·배치 1·순서대로, HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark=False, set_random_seed(0),
  config configs/b2d/v2_teacher/stage2/test_e3_nuim.py, ckpt results/b2d_grpo_20261112/runs/full_s0/final_ema.pth (evaluation/b2d_grpo_20261112_full_s0_ema_det).
모든 10 Hz 프레임을 순서대로 추론하고(시간 뱅크 상태를 평가와 같게), 교사 색인(_index/teacher_*.jsonl)에 있는 2 Hz 키프레임만 기록한다.
B2D 계획 구조(nuScenes 와 다름): 명령 묶음 없음(ego_fut_cmd 1), 모드 M 개 계획 질의 = SparsePlanAlignRefinementModule 의 align_query
  (temp/spat 묶음 질의 합, plan_cls_branch 입력) — temp·spat 네 묶음이 같은 cls 를 공유한다. 배포 선택 = anchor_refer(spat 2m) cls argmax,
  평가 궤적 = plan_temp_2hz(같은 모드 번호). → feat = 마지막 plan_refine 층 plan_cls_branch 입력 (M, 256).
기록(키프레임마다): token(교사 형식 '<clip>/<frame:05d>'), idx, scene(clip), feat (M,256) fp16, cls (M,) (hook = select 의 refer 묶음 cls),
  reg_<묶음> (M,6,2) temp_5hz·spat_2m·temp_2hz·spat_5m 누적 궤적, sel(배포 모드 번호), plan_* (출력 dict 의 선택 궤적 전부),
  coll_box (M,) temp_2hz 묶음 박스 재채점 벌점 여부(pd.rescore 를 복사본에 다시 불러 계산 — 선택에는 안 쓰임, X0 의 충돌 특징 자리),
  gt (6,2) 2 Hz 누적, gt_mask (6,), ego_status, cmd, target_point, metric(모델이 계산한 STP3 지표), 충돌 재계산용 gt_bboxes_3d·gt_attr_labels(원본, remap 전).
단언(어긋나면 멈춤, 건너뛰지 않음):
  (1) hook cls = select 에 들어간 refer 묶음 cls (≤ 1e-6), feat 모양 (M,256)
  (2) val: 출력 plan_temp_2hz·plan_spat_2m = 배포 평가 results.pkl 의 같은 표본 값과 비트 동일(np.array_equal)
  (3) 모든 표본: 출력 plan_temp_2hz = reg_temp_2hz[sel] 비트 동일
사용: CUDA_VISIBLE_DEVICES=2 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/nusc_action_head/dump_b2d.py --split val|train --out <dir>
        [--start i --end j (클립 경계 색인)] [--max_samples N (스모크)] [--ref_results evaluation/b2d_grpo_20261112_full_s0_ema_det/results.pkl]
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

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))   # 수정(2026-12-02): 사본 위치가 한 단계 깊음
sys.path.insert(0, ROOT)
CONFIG = "configs/b2d/v2_teacher/stage2/test_e3_nuim.py"
CKPT = "results/b2d_grpo_20261112/runs/full_s0/final_ema.pth"
REF = "evaluation/b2d_grpo_20261112_full_s0_ema_det/results.pkl"
IDX = "data/bench2drive/laq_cache/_index"
EGO_IN = "data/infos/b2d_20261106/b2d_ego_input_{}.pkl"
REG_GROUPS = [("temp", "5hz"), ("spat", "2m"), ("temp", "2hz"), ("spat", "5m")]


def clip_starts(infos):
    return [0] + [i for i in range(1, len(infos)) if infos[i]["folder"] != infos[i - 1]["folder"]]


def teacher_tokens(split):
    s = set()
    for f in sorted(os.listdir(os.path.join(ROOT, IDX))):
        if f.startswith("teacher_") and f.endswith(".jsonl"):
            for ln in open(os.path.join(ROOT, IDX, f)):
                d = json.loads(ln)
                if d["part"].split(".")[0] == split:
                    s.add(d["token"])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--max_samples", type=int, default=0)
    ap.add_argument("--ref_results", default=REF)
    ap.add_argument("--ckpt", default=CKPT, help="수정(2026-12-02): 새 GRPO(통일 레시피) 체크포인트 경로 — 바꾸면 --ref_results 도 그 평가의 results.pkl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=4000, help="키프레임 이만큼마다 part 파일로 저장(진행 보존·메모리)")
    ap.add_argument("--warm_start", type=int, default=-1, help="이 클립 경계부터 추론(기록·검사는 --start 부터) — 직전 클립 상태 재현용")
    ap.add_argument("--kf_shard", default="", help="k/n: 교사 키프레임 흐름만(데이터셋 순서) 추론하고 그 목록을 클립 경계에서 n 등분한 k 번째 — train 전용")
    ap.add_argument("--diag", action="store_true", help="진단 전용: val 비트 불일치를 멈추지 않고 프레임별로 출력(산출물에 smoke 표시)")
    a = ap.parse_args()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not (cvd.isdigit() and cvd != "1" and (cvd != "0" or os.environ.get("HIPAD_ALLOW_GPU0") == "1")):
        raise SystemExit("단일 GPU(2·3, GPU0 은 HIPAD_ALLOW_GPU0=1) — GPU1(B2D CARLA) 금지")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(배포 평가 재현)")
    import torch
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector
    from torch.utils.data import Subset
    from tools.select_splat_rescore import _setup

    cfg = _setup(CONFIG, {"cudnn_benchmark": False})
    torch.backends.cudnn.benchmark = False
    cfg.model.pretrained = None; cfg.model.train_cfg = None
    dcfg = copy.deepcopy(cfg.data.test); dcfg.test_mode = True; dcfg.pop("samples_per_gpu", None)
    if a.split == "train":
        dcfg.ann_file = cfg.data.train.ann_file
        dcfg.ego_input_file = EGO_IN.format("train")       # 학습 config data.train.ego_input_file 과 같은 파일
    for k, want in (("ann_file", f"_{a.split}.pkl"), ("ego_input_file", f"_{a.split}.pkl")):
        if not str(dcfg[k]).endswith(want):
            raise SystemExit(f"{k} {dcfg[k]} 이 {a.split} 분할이 아니다")
    dcfg.work_dir = os.path.join("./work_dirs", cfg.get("run_name") or "b2d_action_dump")
    ds = build_dataset(dcfg)
    infos = ds.data_infos
    starts = clip_starts(infos)
    end = len(infos) if a.end < 0 else a.end
    if a.start not in starts or (end != len(infos) and end not in starts):
        raise SystemExit(f"--start/--end 는 클립 경계여야 한다 ({a.start}, {end})")
    ws = a.start if a.warm_start < 0 else a.warm_start
    if ws not in starts or ws > a.start:
        raise SystemExit(f"--warm_start {ws} 는 --start 이하의 클립 경계여야 한다")
    idx = list(range(ws, end))
    if a.max_samples:
        idx = idx[:(a.start - ws) + a.max_samples]
    want = teacher_tokens(a.split)
    tok_of = lambda i: f"{os.path.basename(infos[i]['folder'].rstrip('/'))}/{int(infos[i]['frame_idx']):05d}"
    if a.kf_shard:
        # 수정(2026-12-02 12:5x): train 은 교사 키프레임 흐름만 추론한다. 근거: B2D 데이터셋 순서(split_group 5)에서 한 클립의 키프레임 흐름(2 Hz)은
        #   연속 구간이고 시간 뱅크의 같은 클립 이력은 그 흐름뿐이다(다른 위상 흐름은 다른 그룹 = 멀리 떨어진 순서). 키프레임 밖 프레임은 머리가 쓰지 않는다.
        #   전수 순차와 달라지는 것은 클립 경계 너머 상태 이월(직전에 처리된 클립이 다름)뿐 — 이월은 배포 평가에서도 데이터셋 순서에 따른 부산물이다.
        #   train 은 비교 기준(results.pkl)이 없고, val 은 전 프레임 순차·비트 동일 그대로다. 문서 docs/b2d_action_head_20261202.md §2.
        if a.split != "train" or a.max_samples or a.warm_start >= 0 or a.start != 0 or a.end >= 0:
            raise SystemExit("--kf_shard 는 train 전체에서만")
        k, nsh = (int(v) for v in a.kf_shard.split("/"))
        kf = [i for i in range(len(infos)) if tok_of(i) in want]
        cs = [0] + [j for j in range(1, len(kf)) if infos[kf[j]]["folder"] != infos[kf[j - 1]]["folder"]] + [len(kf)]
        cuts = [0] + [min(cs, key=lambda c: abs(c - len(kf) * q / nsh)) for q in range(1, nsh)] + [len(kf)]
        idx = kf[cuts[k]:cuts[k + 1]]
        print(f"[kf_shard {k}/{nsh}] 키프레임 흐름 {len(kf)} 중 {len(idx)} (목록 색인 {cuts[k]}..{cuts[k + 1]})", flush=True)
    os.makedirs(a.out, exist_ok=True)
    set_random_seed(0, deterministic=False)          # tools/test.py 기본(--seed 0, deterministic False)과 같음
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load; torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, a.ckpt, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    head = model.module.head
    pd = head.onedecoder_head.plan_decoder
    at = [tuple(t) for t in pd.anchor_types]
    ref_g = at.index(tuple(pd.anchor_refer)); gi = {g: at.index(g) for g in REG_GROUPS}
    if pd.ego_fut_cmd != 1 or pd.rescore_mode != "box":
        raise SystemExit(f"B2D 가정 위반: ego_fut_cmd {pd.ego_fut_cmd} rescore {pd.rescore_mode}")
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
        rec.update(cls={g: cls_preds[i][0, 0].detach().float().cpu().numpy().copy() for g, i in [(at[ref_g], ref_g)] + list(gi.items())},
                   reg={g: reg_preds[i][0, 0].detach().float().cpu().numpy().copy() for g, i in gi.items()},
                   boxes=data["gt_bboxes_3d"][0].detach().cpu().clone() if "gt_bboxes_3d" in data else None,
                   attr=data["gt_attr_labels"][0].detach().cpu().clone() if "gt_attr_labels" in data else None,
                   ego_status=data["ego_status"][0].detach().float().cpu().numpy().copy() if "ego_status" in data else None,
                   cmd=int(data["gt_ego_fut_cmd"][0].argmax()) if "gt_ego_fut_cmd" in data else -1,
                   target=data["target_point"][0].detach().float().cpu().numpy().copy() if "target_point" in data else None,
                   gt=data["gt_ego_fut_trajs_2hz"][0].detach().float().cpu().numpy().copy(),
                   gt_mask=data["gt_ego_fut_masks_2hz"][0].detach().float().cpu().numpy().copy())
        # 수정(2026-12-02): 선택 스택 ④ — 모델 자신의 예측(rescore 와 같은 입력): 검출 앵커·확신도(≥ 0.15)·클래스, 운동 예측 점수(sigmoid)·누적 변위
        dc = det_output["classification"][-1][0].sigmoid().float(); conf, lab = dc.max(-1)
        keep = (conf >= 0.15).nonzero()[:, 0]
        rec.update(ag_anchor=det_output["prediction"][-1][0][keep].detach().float().cpu().numpy().copy(),
                   ag_conf=conf[keep].detach().cpu().numpy().copy(), ag_label=lab[keep].detach().cpu().numpy().copy(),
                   ag_mcls=motion_output["classification"][-1][0][keep].sigmoid().detach().float().cpu().numpy().copy(),
                   ag_mreg=motion_output["prediction"][-1][0][keep].cumsum(-2).detach().float().cpu().numpy().copy())
        # temp_2hz 묶음 박스 재채점 벌점(선택에는 안 쓰임 — X0 충돌 특징 자리).
        # 수정(2026-12-02 12:5x): 종전엔 rescore 를 복사본에 한 번 더 불렀다(프레임당 ≈0.1 s 추가, CPU 경합에서 rescore 가 병목) →
        #   select 안 원래 rescore 호출의 입력·출력을 그대로 잡는다(같은 계산 1 회, 값 동일 — 스모크 40 표본 비트 대조).
        rec["rs"] = None
        cap["in_select"] = True
        try:
            out = orig(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
        finally:
            cap["in_select"] = False
        rec["coll_box"] = None if rec["rs"] is None else (rec["rs"][1] != rec["rs"][0])[0].cpu().numpy().copy()
        rec["feat"], rec["hcls"] = cap["feat"].copy(), cap["cls"].copy()
        return out
    pd.select = rec_select
    orig_rs = pd.rescore

    def rec_rescore(plan_cls, *args, **kw):
        c_in = plan_cls.detach().clone()
        o = orig_rs(plan_cls, *args, **kw)
        if cap.get("in_select"):
            if rec.get("rs") is not None:
                raise RuntimeError("select 안 rescore 가 두 번 불림(temp_2hz 하나 기대)")
            rec["rs"] = (c_in, o[0].detach().clone())
        return o
    pd.rescore = rec_rescore

    res_ref = None
    if a.split == "val":
        _tl = torch.load; torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
        try:
            res_ref = pickle.load(open(os.path.join(ROOT, a.ref_results), "rb"))
        finally:
            torch.load = _tl
        if len(res_ref) != len(infos):
            raise RuntimeError(f"results.pkl 길이 {len(res_ref)} ≠ val {len(infos)}")

    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    buf, part, n_kf, n_chk, n_all = [], 0, 0, 0, 0
    mdiff = dict(hcls=0.0)
    t0 = time.time()

    def flush():
        nonlocal buf, part
        if buf:
            p = os.path.join(a.out, f"part_{part:03d}.pt")
            torch.save(buf, p + ".tmp"); os.replace(p + ".tmp", p)
            part += 1; buf = []

    for j, data in enumerate(loader):
        i = idx[j]; info = infos[i]; cap.clear(); rec.clear()
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        rb = r.get("img_bbox", r)
        if "feat" not in rec:
            raise RuntimeError(f"색인 {i}: select/hook 미호출")
        feat, hcls = rec["feat"][0], rec["hcls"][0]
        M = rec["cls"][at[ref_g]].shape[0]
        if feat.shape != (M, 256) or hcls.shape != (M, 1):
            raise RuntimeError(f"색인 {i}: 질의 모양 {feat.shape} / hook cls {hcls.shape} (M {M})")
        d1 = float(np.abs(hcls[:, 0] - rec["cls"][at[ref_g]]).max()); mdiff["hcls"] = max(mdiff["hcls"], d1)
        if d1 > 1e-6:
            raise RuntimeError(f"색인 {i}: hook cls ≠ select refer cls ({d1})")
        sel = int(np.argmax(rec["cls"][at[ref_g]]))
        plan = {k: np.asarray(v, np.float32) for k, v in rb.items() if k.startswith("plan_") and k not in ("plan_modes", "plan_mode_probs")}
        if not np.array_equal(plan["plan_temp_2hz"], rec["reg"][("temp", "2hz")][sel]):
            raise RuntimeError(f"색인 {i}: 출력 plan_temp_2hz ≠ reg_temp_2hz[sel]")
        if i < a.start:                       # 데우기 구간 — 기록·검사 안 함
            continue
        if res_ref is not None:
            rr = res_ref[i].get("img_bbox", res_ref[i])
            for k in ("plan_temp_2hz", "plan_spat_2m"):
                if a.diag:
                    print(f"[diag] {i} {k} 최대 차 {np.abs(np.asarray(rr[k], np.float32) - plan[k]).max():.3e}", flush=True)
                    continue
                if not np.array_equal(np.asarray(rr[k], np.float32), plan[k]):
                    raise RuntimeError(f"색인 {i}: {k} 가 배포 평가 results.pkl 과 비트 동일하지 않다 "
                                       f"(최대 차 {np.abs(np.asarray(rr[k], np.float32) - plan[k]).max()})")
            n_chk += 1
        n_all += 1
        clip = os.path.basename(info["folder"].rstrip("/")); tok = tok_of(i)
        if tok in want:
            met = r.get("metric_results")
            buf.append(dict(idx=i, token=tok, scene=clip, feat=feat.astype(np.float16), cls=rec["cls"][at[ref_g]],
                            reg={f"{g[0]}_{g[1]}": v for g, v in rec["reg"].items()}, sel=sel, plan=plan, coll_box=rec["coll_box"],
                            gt=rec["gt"], gt_mask=rec["gt_mask"], ego_status=rec["ego_status"], cmd=rec["cmd"], target=rec["target"],
                            boxes=rec["boxes"], attr=rec["attr"], ag_anchor=rec["ag_anchor"], ag_conf=rec["ag_conf"], ag_label=rec["ag_label"],
                            ag_mcls=rec["ag_mcls"], ag_mreg=rec["ag_mreg"], metric=None if met is None else {k: float(v) for k, v in met.items()}))
            n_kf += 1
            if len(buf) >= a.chunk:
                flush()
        if (j + 1) % 1000 == 0:
            el = time.time() - t0
            print(f"[{j + 1}/{len(idx)}] {el:.0f}s ({el / (j + 1):.3f}s/프레임) 키프레임 {n_kf} val 비트 검사 {n_chk} hook 최대 차 {mdiff}", flush=True)
    flush()
    meta = dict(split=a.split, config=CONFIG, checkpoint=os.path.realpath(a.ckpt), start=a.start, warm_start=ws, end=end, diag=bool(a.diag), kf_shard=a.kf_shard, n_frames=n_all, n_keyframes=n_kf,
                n_parts=part, smoke=bool(a.max_samples or a.diag), n_bitexact_vs_results_pkl=n_chk, maxdiff=mdiff, hooked=names, M=int(M),
                anchor_types=[list(t) for t in at], anchor_refer=list(pd.anchor_refer), time=time.strftime("%F %T"), sec=time.time() - t0)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(a.out, "DONE"), "w").write(time.strftime("%F %T") + "\n")
    print(f"[완료] 프레임 {n_all} 키프레임 {n_kf} val 비트 동일 {n_chk} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
