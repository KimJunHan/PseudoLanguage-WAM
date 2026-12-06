# 수정(2026-12-06): B2D C2 최종 사슬용 사본(원본 dump_plan_modes_b2d.py 무수정, 아래 GPU 규칙 한 곳만 다름). 원 머리: 수정(2026-11-12): B2D MCMC SFT 준비(기동 전) — 새 파일. tools/plan_scorer/dump_plan_feats.py(nuScenes, 무수정)의 B2D 판.
"""고정된 B2D 2단계 모델로 한 분할(train/val) 전체를 평가와 같은 순서·설정으로 추론하며 MCMC 정답 생성 입력을 덤프한다.

nuScenes 덤프와 다른 점(B2D 계획 구조·평가기가 다르기 때문):
  - B2D 계획 앵커 묶음은 10 개, 명령 묶음 1 개(ego_fut_cmd=1), 모드 48 개. 평가 출력 plan_temp_2hz = ("temp","2hz") 묶음 회귀값 중
    모드 선택 기준 묶음(anchor_refer = ("spat","2m"))의 분류 점수 argmax 모드(plan_decoder.py select). 그래서 덤프하는 것은
      modes (48,6,2)      ("temp","2hz") 묶음 48 모드 누적 궤적(lidar, +y 전방, 0.5 s 간격) — 평가가 고르는 후보 전체
      raw_logits (48,)    anchor_refer 묶음 분류 점수(선택 기준; B2D 의 rescore 는 ("temp","2hz") 묶음 점수만 바꾸고 선택에는 쓰이지 않는다)
    를 SparsePlanDecoder.select 직전(명령 선택 전, 누적합 뒤)의 입력에서 복사해 얻는다(훅 = 인스턴스 메서드 감싸기, 계산 불변).
  - 평가기 = models/head/sparse_head.py compute_planner_metric_stp3 + models/loader/evaluation/planning/metric_stp3.py(ST-P3 방식:
    L2 시점 평균, 미래 물체 박스를 BEV 0.5 m 격자에 칠한 점유와 자차 박스 겹침, GT 궤적이 충돌한 시점은 제외).
    PlanningMetric.get_label 에 들어가는 입력(remap 뒤 gt_bboxes_3d (N,9), gt_attr_labels (N,34))을 그대로 복사해 저장한다 →
    정답 생성기가 같은 함수로 같은 점유를 다시 만든다. 덤프는 매 표본 이 입력으로 평가기를 다시 계산해 모델 실행 중 계산된
    metric_results(plan_L2_1..3s, plan_obj_box_col_1..3s)와 같은지 확인한다(다르면 중단 — 건너뛰지 않음).
  - 평가 GT 궤적 gt_ego_fut_trajs_2hz·마스크·ego_status·명령은 같은 감싸기에서 data 로부터 복사한다(info 에는 없다 — B2D 데이터셋이
    프레임 자세로 계산).
  - B2D 데이터셋은 split_group 5 로 프레임을 5 묶음으로 나눠 늘어놓으므로 같은 장면(folder)이 데이터셋 순서에서 5 번 나온다.
    샤드 = folder 가 바뀌는 연속 구간 묶음(장면 재등장 허용), 샤드 끝마다 시간 뱅크 상태 저장 → 재개 시 복원(nuScenes 덤프와 같은 방식).
  - train 분할은 data.test(테스트 파이프라인·test_mode)에 ann_file 과 ego_input_file 만 data.train 의 것으로 바꿔 쓴다.
  - 결정적 커널(HIPAD_DAF_DETERMINISTIC)은 쓰지 않는다(덤프 = 학습 입력 생성; 사용자 결정 "결정성은 최종 평가 추론만").
검사(매 표본, 다르면 중단): (a) plan_temp_2hz == modes[argmax raw_logits] (1e-5) (b) plan_mode_probs == softmax(raw_logits) (1e-5)
  (c) 저장한 평가기 입력으로 다시 계산한 6 개 지표 == metric_results (1e-5) (d) fut_valid_flag == 마스크 완비.
  (val, --results) 평가 results.pkl 의 plan_temp_2hz 와 차이를 기록(비결정 수준 넘으면 중단 — nuScenes 덤프와 같은 기준).

출력(--out): manifest.json, shard_XXXX.npz(아래 키), shard_XXXX.state.pt(뱅크 상태)
  idx, token(U96), folder(U128), frame_idx, timestamp, modes (n,48,6,2) f32, raw_logits (n,48) f32, sel (n,), plan (n,6,2) f32,
  gt_disp (n,6,2) f32(평가 GT 시점별 변위), gt_traj (n,6,2) f32(누적), gt_mask (n,6) f32, ego_status (n,6) f32, cmd (n,),
  metric (n,6) f64(plan_L2_1..3s, plan_obj_box_col_1..3s), valid (n,) bool,
  box_counts (n,), boxes (K,9) f32, attr (K,34) f32  (표본별 평가기 입력을 이어 붙임)
사용: CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. python tools/mcmc_sft/dump_plan_modes_b2d.py <test_config> <ckpt> --split train --out <dir>
      스모크(검증 전용, manifest smoke 표시 → 정답 생성기가 거부): --smoke_samples 20 [--random_init] [--max_gpu_mib 20000]
병렬(수정 2026-11-17, --parallel): 여러 GPU 프로세스가 같은 --out 의 샤드를 shard_XXXX.claim 으로 나눠 맡는다(판단·기록은
  claims.lock flock 안에서만; 소유자 생존 = PID + /proc 시작 시각 일치; 죽은 소유자 샤드 인수는 샤드당 --max_takeovers 회까지).
  시간 뱅크는 folder 가 바뀌어도 비워지지 않으므로(ego·plan 뱅크의 시간 특징과 det 뱅크의 cached_feature 는
  temp_gnn 의 key/value 로 |dt| 와 무관하게 들어간다 — models/decoder/unified_decoder.py temp_gnn, temporal_bank/*.get) 샤드 k 는
  "색인 max(0, s0 - W) 에서 빈 뱅크로 시작 → W 프레임 예열(출력 버림, 끝 프레임들 shard_XXXX.warm.npz 로 기록) → 샤드 프레임"으로
  계산한다(W = --warmup_frames; 샤드 0 은 순차 덤프와 같은 시작). 어느 워커가 맡든 같은 절차라 결과는 샤드 번호만의 함수
  (비결정 커널 수준 차이 제외). 커밋 순서 = warm·state·par.json 뒤 npz(= 완료 표식). 임시 파일 이름은 PID 별(동시 기록 안전).
  --hold: 맡을 샤드가 없어도 모든 샤드가 생길 때까지 기다리며 죽은 워커의 샤드를 인수한다(GPU2 붙잡기는 런처의 gpu_hold_b2d.py 가 한다).
"""
import argparse
import copy
import functools
import importlib
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
METRIC_KEYS = ("plan_L2_1s", "plan_L2_2s", "plan_L2_3s", "plan_obj_box_col_1s", "plan_obj_box_col_2s", "plan_obj_box_col_3s")
SHARD_KEYS = ("idx", "token", "folder", "frame_idx", "timestamp", "modes", "raw_logits", "sel", "plan", "gt_disp", "gt_traj",
              "gt_mask", "ego_status", "cmd", "metric", "valid", "box_counts", "boxes", "attr")
PER_SAMPLE = tuple(k for k in SHARD_KEYS if k not in ("boxes", "attr"))


def shard_path(d, k):
    return os.path.join(d, f"shard_{k:04d}.npz")


def state_path(d, k):
    return os.path.join(d, f"shard_{k:04d}.state.pt")


def file_sig(path):
    rp = os.path.realpath(path)
    st = os.stat(rp)
    return {"path": path, "realpath": rp, "size": st.st_size, "mtime": int(st.st_mtime)}


def load_dump(d, require_complete=True):
    """덤프 전체를 표본 순서로 이어 붙인다. boxes/attr 는 표본별 목록."""
    man = json.load(open(os.path.join(d, "manifest.json")))
    ps = [shard_path(d, k) for k in range(len(man["shards"]))]
    have = [p for p in ps if os.path.exists(p)]
    if require_complete and len(have) != len(ps):
        raise RuntimeError(f"{d}: 샤드 {len(have)}/{len(ps)} — 미완료 덤프")
    parts = {k: [] for k in PER_SAMPLE}
    boxes, attr = [], []
    for p in have:
        z = np.load(p, allow_pickle=False)
        for k in PER_SAMPLE:
            parts[k].append(z[k])
        # 수정(2026-11-19): boxes·attr·box_counts 를 샤드마다 한 번만 읽는다. NpzFile 은 z[키] 접근마다 배열 전체를 다시 풀어
        # 새 배열을 만들고, 표본별 조각(view)이 그 전체 배열을 붙잡아 표본 수 × (1.6+6.0 MB) ≈ 1.7 TB 가 상주했다 — 컨테이너
        # 메모리 상한(1000 GiB)·memory.oom.group=1 로 11-19 컨테이너 전체가 4 회 죽은 원인. 값·순서·모양은 그대로다.
        bx, at = z["boxes"], z["attr"]
        o = 0
        for c in z["box_counts"]:
            boxes.append(bx[o:o + c]); attr.append(at[o:o + c]); o += int(c)
        if o != len(bx):
            raise RuntimeError(f"{p}: box_counts 합 != boxes 행 수")
    out = {k: np.concatenate(v, 0) for k, v in parts.items()}
    out["boxes"], out["attr"], out["manifest"] = boxes, attr, man
    if require_complete:
        n = man["num_samples"]
        if not np.array_equal(out["idx"], np.arange(n)):
            raise RuntimeError(f"{d}: 표본 색인이 0..{n - 1} 연속이 아니다")
    return out


def run_shards(infos, spp):
    """folder 가 바뀌는 연속 구간(run) 경계에 맞춘 샤드. 구간 안 frame_idx 증가 단언(split_group 으로 같은 folder 재등장은 허용)."""
    starts = [0]
    for i in range(1, len(infos)):
        if infos[i]["folder"] != infos[i - 1]["folder"]:
            starts.append(i)
        elif int(infos[i]["frame_idx"]) <= int(infos[i - 1]["frame_idx"]):
            raise RuntimeError(f"색인 {i}: 같은 folder 구간 안 frame_idx 가 증가하지 않는다 — 평가 순서 재현 불가")
    starts.append(len(infos))
    return [(starts[s], starts[min(s + spp, len(starts) - 1)]) for s in range(0, len(starts) - 1, spp)]


def recompute_metric(PM, boxes, attr, plan, gt_traj, valid):
    """sparse_head.compute_planner_metric_stp3 와 같은 식(같은 PlanningMetric 함수)으로 6 지표. 입력은 remap 뒤 값."""
    import torch
    seg, ped = PM.get_label(torch.from_numpy(boxes.copy()), torch.from_numpy(attr.copy())[None])   # 평가기 입력 모양 (1, A, 34)
    occ = torch.logical_or(seg, ped)
    out = []
    if not valid:
        return np.zeros(6), occ
    p = torch.from_numpy(plan.astype(np.float32))[None]
    g = torch.from_numpy(gt_traj.astype(np.float32))[None]
    l2, col = [], []
    for i in range(3):
        t = (i + 1) * 2
        l2.append(PM.compute_L2(p[0, :t], g[0, :t]))
        _, bc = PM.evaluate_coll(p[:, :t], g[:, :t], occ)
        col.append(bc.mean().item())
    return np.array(l2 + col, np.float64), occ


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint", help="체크포인트 경로. --random_init 이면 'none'(스모크 전용)")
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", default=None, help="(val) 평가 results.pkl — plan_temp_2hz 대조")
    ap.add_argument("--ref_gross_tol", type=float, default=2.0)
    ap.add_argument("--ref_mean_tol", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--runs_per_shard", type=int, default=200, help="샤드당 folder 연속 구간 수")
    ap.add_argument("--smoke_samples", type=int, default=0)
    ap.add_argument("--random_init", action="store_true", help="스모크 전용: 가중치 적재 없이(무작위 초기화) 배관만 검사")
    ap.add_argument("--max_gpu_mib", type=int, default=0)
    # 수정(2026-11-17): 사용자 요청 "덤프 시간 단축(여러 GPU 병렬, 내용 불변)" — 병렬 모드 인자(기본값이면 종전과 같은 순차 덤프)
    ap.add_argument("--parallel", action="store_true", help="샤드 claim 병렬 모드(여러 프로세스가 같은 --out 공유)")
    ap.add_argument("--warmup_frames", type=int, default=-1, help="(--parallel) 샤드 시작 전 빈 뱅크에서 예열할 프레임 수(필수, >= 0)")
    ap.add_argument("--shard_range", default=None, help="(--parallel) 맡을 수 있는 샤드 a:b (기본 전체; 검증용)")
    ap.add_argument("--hold", action="store_true", help="(--parallel) 모든 샤드가 생길 때까지 기다리며 죽은 워커 샤드 인수")
    ap.add_argument("--hold_poll", type=int, default=30)
    ap.add_argument("--max_takeovers", type=int, default=2, help="(--parallel) 죽은 워커 샤드 인수 한도(샤드당)")
    from mmcv import DictAction
    ap.add_argument("--cfg-options", nargs="+", action=DictAction, default=None)
    return ap.parse_args()


def main():
    a = parse()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    # 수정(2026-11-17): 병렬 모드에서만 GPU1·3(NAVSIM 전용) 을 HIPAD_B2D_DUMP_ALLOW_GPU13=1(사용자 승인 표시)일 때 허용
    #   #이전 if not (cvd == "2" or (cvd == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1")):
    borrow = a.parallel and cvd in ("1", "3") and os.environ.get("HIPAD_B2D_DUMP_ALLOW_GPU13") == "1"
    # 수정(2026-12-06): B2D 통합 C2 최종 사슬 사본 — GPU 규칙만 다름: C2B2D_ALLOW_GPU=<번호> 가 CUDA_VISIBLE_DEVICES 와 같으면 허용(사슬이 명시).
    #   계산·검사·출력 형식은 원본(tools/mcmc_sft/dump_plan_modes_b2d.py) 그대로. 선택 logit 캡처 위치(select 입력)는 C2 재채점 뒤라 그대로 맞다.
    c2_ok = cvd is not None and os.environ.get("C2B2D_ALLOW_GPU") == cvd
    if not (cvd == "2" or (cvd == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1") or borrow or c2_ok):
        raise SystemExit("B2D 는 GPU2 전용(CUDA_VISIBLE_DEVICES=2). GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만(짧은 스모크). "
                         "GPU1·3 은 --parallel + HIPAD_B2D_DUMP_ALLOW_GPU13=1 일 때만.")
    if a.parallel and a.warmup_frames < 0:
        raise SystemExit("--parallel 에는 --warmup_frames(>= 0) 필수")
    if not a.parallel and (a.warmup_frames >= 0 or a.shard_range or a.hold):
        raise SystemExit("--warmup_frames/--shard_range/--hold 는 --parallel 전용")
    if a.random_init and not a.smoke_samples:
        raise SystemExit("--random_init 은 --smoke_samples 와만 쓴다")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC"):
        raise SystemExit("덤프에는 HIPAD_DAF_DETERMINISTIC 를 쓰지 않는다(결정적 커널은 최종 평가 추론 전용) — unset 후 실행")
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataset, build_dataloader
    if a.max_gpu_mib > 0:
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_mib * 2 ** 20 / tot), 0)

    cfg = Config.fromfile(a.config)
    if a.cfg_options:
        cfg.merge_from_dict(a.cfg_options)
    if cfg.get("custom_imports", None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg["custom_imports"])
    importlib.import_module(os.path.dirname(cfg.plugin_dir).replace("/", "."))
    from projects.mmdet3d_plugin.models.decoder.temporal_bank.stream_state import bank_state_keys, save_bank_state, load_bank_state
    from projects.mmdet3d_plugin.models.loader.evaluation.planning.metric_stp3 import PlanningMetric

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    ds_cfg = copy.deepcopy(cfg.data.test)
    ds_cfg.test_mode = True
    if ds_cfg.pop("samples_per_gpu", 1) != 1:
        raise SystemExit("data.test.samples_per_gpu != 1 — 평가(배치 1, 순차)와 다르다")
    if ds_cfg.type != "Bench2DriveDataset":
        raise SystemExit(f"data.test.type {ds_cfg.type} — B2D 평가 데이터셋이 아니다")
    if a.split == "train":
        ds_cfg.ann_file = cfg.data.train.ann_file
        if "ego_input_file" in ds_cfg:
            ds_cfg.ego_input_file = cfg.data.train.ego_input_file
    if not os.path.basename(ds_cfg.ann_file).endswith(f"_{a.split}.pkl"):
        raise SystemExit(f"ann_file {ds_cfg.ann_file} 가 분할 {a.split} 와 맞지 않는다")
    if "ego_input_file" in ds_cfg and not os.path.basename(ds_cfg.ego_input_file).endswith(f"_{a.split}.pkl"):
        raise SystemExit(f"ego_input_file {ds_cfg.ego_input_file} 가 분할 {a.split} 와 맞지 않는다")
    ds = build_dataset(ds_cfg)
    infos = ds.data_infos
    N_all = len(infos)
    shards = run_shards(infos, a.runs_per_shard)
    if a.smoke_samples > 0:
        n_sm = min(a.smoke_samples, N_all)
        shards = [(s0, min(s1, n_sm)) for s0, s1 in shards if s0 < n_sm]

    os.makedirs(a.out, exist_ok=True)
    man = {"config": a.config, "checkpoint": None if a.random_init else file_sig(a.checkpoint), "split": a.split,
           "ann_file": ds_cfg.ann_file, "ego_input_file": ds_cfg.get("ego_input_file"),
           "num_samples": shards[-1][1] if a.smoke_samples else N_all, "shards": shards, "smoke": bool(a.smoke_samples),
           "random_init": bool(a.random_init), "cfg_options": dict(a.cfg_options or {}),
           "modes": "('temp','2hz') group, cumulative, lidar +y forward", "logits": "anchor_refer group cls (selection score)",
           "evaluator": "models/head/sparse_head.py compute_planner_metric_stp3 inputs (remapped)"}
    man_p = os.path.join(a.out, "manifest.json")
    if a.parallel and not os.path.exists(man_p):
        # 수정(2026-11-17): 병렬 — 여러 워커가 동시에 만들 수 있으므로 PID 임시 파일 → os.link(있으면 실패)로 원자적 생성. 내용은 종전과 같다.
        _tmp = f"{man_p}.tmp{os.getpid()}"
        json.dump(man, open(_tmp, "w"), indent=1, ensure_ascii=False)
        try:
            os.link(_tmp, man_p)
        except FileExistsError:
            pass
        finally:
            os.unlink(_tmp)
    if os.path.exists(man_p):
        old = json.load(open(man_p))
        old["shards"] = [tuple(s) for s in old["shards"]]
        cmp = dict(man, shards=[tuple(s) for s in shards])
        diff = [k for k in ("config", "checkpoint", "split", "ann_file", "ego_input_file", "num_samples", "shards", "smoke",
                            "random_init", "cfg_options") if old.get(k) != cmp.get(k)]
        if diff:
            raise SystemExit(f"{a.out} 의 기존 manifest 와 다르다({diff}) — 다른 출력 폴더를 쓸 것")
    else:
        json.dump(man, open(man_p, "w"), indent=1, ensure_ascii=False)
    done = [os.path.exists(shard_path(a.out, k)) for k in range(len(shards))]
    if all(done):
        print(f"[완료] {a.out}: 샤드 {len(shards)} 개 모두 있다")
        return
    first = done.index(False)
    if a.parallel:
        # 수정(2026-11-17): 병렬 — 순차 연속 가정 대신 claim. 맡을 수 있는 샤드 범위(기본 전체)
        if a.shard_range:
            _r0, _r1 = (int(x) for x in a.shard_range.split(":"))
            if not (0 <= _r0 < _r1 <= len(shards)):
                raise SystemExit(f"--shard_range {a.shard_range} 가 샤드 0..{len(shards)} 밖")
        else:
            _r0, _r1 = 0, len(shards)
        par_range = list(range(_r0, _r1))
    elif any(done[first:]):
        raise SystemExit(f"샤드 {first} 이후에 이미 있는 샤드가 있다 — 순차 덤프 가정 위반")

    ref = None
    if a.results:
        if a.split != "val":
            raise SystemExit("--results 대조는 val 전용")
        import pickle  # 저장소 자체 평가 산출물(tools/test.py --out) — 외부 입력 아님
        _tl = torch.load
        torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)
        try:
            res = pickle.load(open(a.results, "rb"))
        finally:
            torch.load = _tl
        if len(res) != N_all:
            raise SystemExit(f"results.pkl 길이 {len(res)} != 데이터셋 {N_all}")
        ref = [np.asarray(r.get("img_bbox", r)["plan_temp_2hz"], np.float32) for r in res]
        del res

    # ---- 모델(tools/test.py 비분산 경로와 같은 순서) ----
    set_random_seed(0, deterministic=False)
    from mmdet.models import build_detector
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    if not a.random_init:
        tl = torch.load
        torch.load = functools.partial(tl, weights_only=False)
        try:
            load_checkpoint(model, a.checkpoint, map_location="cpu")
        finally:
            torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    det = model.module
    head = det.head
    dec = head.onedecoder_head
    pdec = dec.plan_decoder
    if not getattr(head, "evaluate_bench2dive", False):
        raise SystemExit("head.evaluate_bench2dive 가 꺼져 있다 — B2D 평가기 경로가 아니다")
    if not dec.is_init_bank_list:
        dec.init_instance_bank_list()
    types = [tuple(t) for t in pdec.anchor_types]
    i_t2 = types.index(("temp", "2hz"))
    i_ref = types.index(tuple(pdec.anchor_refer))
    if pdec.ego_fut_cmd != 1:
        raise SystemExit(f"ego_fut_cmd {pdec.ego_fut_cmd} — 이 덤프는 B2D 의 명령 묶음 1 개 가정")

    cap = {}
    orig_select = pdec.select

    def select_wrap(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        cap["modes"] = reg_preds[i_t2][:, 0].detach().float().cpu().numpy()        # (B, M, T, 2) 누적
        cap["logits"] = cls_preds[i_ref][:, 0].detach().float().cpu().numpy()      # (B, M)
        return orig_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pdec.select = select_wrap

    orig_metric = head.compute_planner_metric_stp3

    def metric_wrap(bs, results, data, remap_box=True):
        cap["gt_disp"] = data["gt_ego_fut_trajs_2hz"][bs].detach().double().cpu().numpy()
        cap["gt_mask"] = data["gt_ego_fut_masks_2hz"][bs].detach().float().cpu().numpy()
        cap["ego_status"] = data["ego_status"][bs].detach().float().cpu().numpy()
        cap["cmd"] = int(data["gt_ego_fut_cmd"][bs].argmax().item())
        out = orig_metric(bs, results, data, remap_box=remap_box)
        cap["metric"] = out
        return out
    head.compute_planner_metric_stp3 = metric_wrap

    PM_eval = head.planning_metric
    orig_get_label = PM_eval.get_label

    def get_label_wrap(gt_agent_boxes, gt_agent_feats):
        cap["boxes"] = gt_agent_boxes.detach().float().cpu().numpy().copy()        # remap 뒤, get_birds_eye_view_label 변형 전
        cap["attr"] = gt_agent_feats.detach().float().cpu().numpy().reshape(-1, gt_agent_feats.shape[-1]).copy()
        return orig_get_label(gt_agent_boxes, gt_agent_feats)
    PM_eval.get_label = get_label_wrap
    PM = PlanningMetric()

    def bank_objs():
        return {n: getattr(dec, f"{n}_instance_bank_list")[0] for n in ("ego", "det", "map", "plan") if n in dec.query_select}

    def save_state(k):
        st = {"banks": {n: save_bank_state(b, bank_state_keys(b)) for n, b in bank_objs().items()},
              "run_step": dec.run_step, "last_scene_token": getattr(det, "_last_scene_token", None)}
        p = state_path(a.out, k)
        t = f"{p}.tmp{os.getpid()}" if a.parallel else p + ".tmp"  # 수정(2026-11-17): 병렬은 PID 별 임시 이름
        torch.save(st, t); os.replace(t, p)  # #이전 torch.save(st, p + ".tmp"); os.replace(p + ".tmp", p)

    def load_state(k):
        st = torch.load(state_path(a.out, k), map_location="cuda:0", weights_only=False)
        for n, b in bank_objs().items():
            load_bank_state(b, st["banks"][n])
        dec.run_step = st["run_step"]
        if hasattr(det, "_last_scene_token"):
            det._last_scene_token = st["last_scene_token"]

    if first > 0 and not a.parallel:  # 수정(2026-11-17): 병렬은 샤드마다 빈 뱅크 + 예열(아래 run_parallel) #이전 if first > 0:
        if not os.path.exists(state_path(a.out, first - 1)):
            raise SystemExit(f"샤드 {first - 1} 의 뱅크 상태 파일이 없다 — 정확한 재개 불가")
        load_state(first - 1)
        print(f"[재개] 샤드 {first} 부터")

    from torch.utils.data import Subset
    st = {"max_sel_diff": 0.0, "max_prob_diff": 0.0, "max_metric_diff": 0.0, "max_ref_diff": 0.0, "sum_ref_diff": 0.0,
          "n_ref": 0, "n_valid": 0, "n": 0}
    t0 = time.time()

    # 수정(2026-11-17): 병렬 모드 — claim·빈 뱅크·예열. 순차 모드는 종전 순서(first..끝, 예열 없음) 그대로 낸다.
    import socket
    host = socket.gethostname()

    def claim_path(k):
        return os.path.join(a.out, f"shard_{k:04d}.claim")

    def proc_start(pid):
        """/proc/<pid>/stat 22 번째 필드(부팅 뒤 시작 시각, clock tick). 프로세스가 없으면 None — PID 재사용 구분용."""
        try:
            with open(f"/proc/{pid}/stat") as fh:
                t = fh.read()
        except (FileNotFoundError, ProcessLookupError):
            return None
        return t[t.rindex(")") + 2:].split()[19]

    my_start = proc_start(os.getpid())
    import fcntl
    lock_fh = open(os.path.join(a.out, "claims.lock"), "a")

    def read_claim(cp):
        """claim 파일 = 'host pid starttime takeovers gpu time'. 없으면 None."""
        try:
            with open(cp) as fh:
                f = fh.read().split()
        except FileNotFoundError:
            return None
        if len(f) < 4:
            raise SystemExit(f"{cp}: claim 형식 오류 {f} — 사람 확인 필요")
        return {"host": f[0], "pid": int(f[1]), "start": f[2], "takeovers": int(f[3])}

    def write_claim(cp, takeovers):
        t = f"{cp}.tmp{os.getpid()}"
        with open(t, "w") as fh:
            fh.write(f"{host} {os.getpid()} {my_start} {takeovers} gpu{cvd} {time.time():.0f}\n")
        os.replace(t, cp)

    def claim(k):
        """claims.lock(flock) 안에서만 판단·기록 → 두 워커가 같은 죽은 claim 을 동시에 인수하는 경쟁이 없다.
        살아 있는 소유자 = 같은 호스트 + 그 PID 의 /proc 시작 시각이 claim 에 적힌 값과 같음(PID 재사용 배제).
        죽은 소유자의 샤드는 인수하되 샤드당 --max_takeovers 회까지(결정적으로 죽는 샤드를 끝없이 다시 돌리지 않는다)."""
        cp = claim_path(k)
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            if os.path.exists(shard_path(a.out, k)):
                return False
            c = read_claim(cp)
            if c is None:
                write_claim(cp, 0)
                return True
            if c["host"] != host:
                raise SystemExit(f"{cp}: 다른 호스트({c['host']})의 claim — 병렬 덤프는 한 호스트 전용")
            if proc_start(c["pid"]) == c["start"]:
                return False   # 소유자 살아 있음
            if c["takeovers"] >= a.max_takeovers:
                raise SystemExit(f"샤드 {k}: 죽은 워커 인수가 이미 {c['takeovers']} 회(한도 {a.max_takeovers}) — "
                                 f"같은 샤드에서 반복해 죽는다. 원인 확인 필요(마지막 소유자 pid {c['pid']})")
            write_claim(cp, c["takeovers"] + 1)
            print(f"[인수] 샤드 {k}: 죽은 claim(pid {c['pid']}, 인수 {c['takeovers'] + 1}/{a.max_takeovers})", flush=True)
            return True
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)

    def release(k):
        cp = claim_path(k)
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        try:
            c = read_claim(cp)
            if c is not None and c["pid"] == os.getpid() and c["start"] == my_start:
                os.unlink(cp)
        finally:
            fcntl.flock(lock_fh, fcntl.LOCK_UN)

    def reset_banks():
        from projects.mmdet3d_plugin.models.decoder.temporal_bank.stream_state import empty_bank_state
        for b in bank_objs().values():
            load_bank_state(b, empty_bank_state(b, bank_state_keys(b)))
        dec.run_step = 0
        if hasattr(det, "_last_scene_token"):
            det._last_scene_token = None
        # 비운 뱅크가 붙잡던 이전 프레임 metas·텐서는 순환 참조 안에 남아 GC 를 기다린다. 이대로 DataLoader 를 fork 하면
        #   자식 프로세스의 GC 가 그 CUDA 텐서를 해제하다 "CUDA error: initialization error" 로 죽는다(스모크에서 재현).
        #   fork 전에 부모에서 수거한다.
        import gc
        gc.collect()

    def shard_iter():
        if not a.parallel:
            for k in range(first, len(shards)):
                yield k, shards[k][0]
            return
        while True:
            pending = []
            for k in par_range:
                if os.path.exists(shard_path(a.out, k)):
                    continue
                if not claim(k):
                    pending.append(k)
                    continue
                if os.path.exists(shard_path(a.out, k)):
                    release(k)
                    continue
                reset_banks()
                yield k, max(0, shards[k][0] - a.warmup_frames)
                release(k)
            if not pending or not a.hold:
                return
            time.sleep(a.hold_poll)

    for k, w0 in shard_iter():  # 수정(2026-11-17) #이전 for k in range(first, len(shards)):
        s0, s1 = shards[k]
        t_sh = time.time()
        loader = build_dataloader(Subset(ds, list(range(w0, s1))), samples_per_gpu=1, workers_per_gpu=a.workers,
                                  dist=False, shuffle=False)  # 수정(2026-11-17): 예열 w0..s0-1 포함(순차는 w0 = s0) #이전 range(s0, s1)
        rec = {key: [] for key in SHARD_KEYS}
        warm = {"idx": [], "modes": [], "raw_logits": [], "plan": []}
        for j, data in enumerate(loader):
            i = w0 + j  # 수정(2026-11-17) #이전 i = s0 + j
            info = infos[i]
            cap.clear()
            with torch.no_grad():
                r = model(return_loss=False, rescale=True, **data)[0]
            rb = r.get("img_bbox", r)
            need = ("modes", "logits", "gt_disp", "metric", "boxes")
            if any(x not in cap for x in need):
                raise RuntimeError(f"색인 {i}: 훅 캡처 누락 {[x for x in need if x not in cap]}")
            modes = cap["modes"][0]; lg = cap["logits"][0]
            plan = np.asarray(rb["plan_temp_2hz"], np.float32)
            if i < s0:  # 수정(2026-11-17): 병렬 예열 프레임 — 출력은 샤드에 넣지 않고 수렴 검사용으로만 기록
                warm["idx"].append(i); warm["modes"].append(modes.astype(np.float32))
                warm["raw_logits"].append(lg.astype(np.float32)); warm["plan"].append(plan)
                continue
            sel = int(np.argmax(lg))
            d_sel = float(np.abs(plan - modes[sel]).max())
            probs = np.asarray(rb["plan_mode_probs"], np.float64)
            sm = np.exp(lg - lg.max()); sm = sm / sm.sum()
            d_p = float(np.abs(sm - probs).max())
            gt_disp = cap["gt_disp"].reshape(-1, 2)[:6]; gt_mask = cap["gt_mask"].reshape(-1)[:6]
            gt_traj = gt_disp.cumsum(0)
            valid = bool((gt_mask == 1).all())
            md = cap["metric"]
            if bool(md["fut_valid_flag"]) != valid:
                raise RuntimeError(f"색인 {i}: fut_valid_flag {md['fut_valid_flag']} != 마스크 완비 {valid}")
            mine, _ = recompute_metric(PM, cap["boxes"], cap["attr"], plan, gt_traj, valid)
            theirs = np.array([md[x] for x in METRIC_KEYS], np.float64)
            d_m = float(np.abs(mine - theirs).max())
            if d_sel > 1e-5 or d_p > 1e-5 or d_m > 1e-5:
                raise RuntimeError(f"색인 {i}: 검사 실패(선택 모드 차 {d_sel:.2e}, 확률 차 {d_p:.2e}, 평가기 재계산 차 {d_m:.2e}) — 훅 위치·입력 확인")
            st["max_sel_diff"] = max(st["max_sel_diff"], d_sel); st["max_prob_diff"] = max(st["max_prob_diff"], d_p)
            st["max_metric_diff"] = max(st["max_metric_diff"], d_m); st["n"] += 1; st["n_valid"] += int(valid)
            if ref is not None:
                rd = float(np.abs(ref[i] - plan).max())
                st["max_ref_diff"] = max(st["max_ref_diff"], rd); st["sum_ref_diff"] += rd; st["n_ref"] += 1
                if rd > a.ref_gross_tol:
                    raise RuntimeError(f"색인 {i}: results.pkl 과 {rd:.3f} m 차이(> {a.ref_gross_tol}) — 설정·순서·체크포인트 확인")
            if cap["attr"].shape[0] != cap["boxes"].shape[0]:
                raise RuntimeError(f"색인 {i}: 평가기 입력 박스 {cap['boxes'].shape} 와 attr {cap['attr'].shape} 물체 수 다름")
            rec["idx"].append(i); rec["token"].append(str(info.get("sample_token") or f"{info['folder']}_{info['frame_idx']}"))
            rec["folder"].append(str(info["folder"])); rec["frame_idx"].append(int(info["frame_idx"]))
            rec["timestamp"].append(float(info["frame_idx"]) / 10); rec["modes"].append(modes.astype(np.float32))
            rec["raw_logits"].append(lg.astype(np.float32)); rec["sel"].append(sel); rec["plan"].append(plan)
            rec["gt_disp"].append(gt_disp.astype(np.float32)); rec["gt_traj"].append(gt_traj.astype(np.float32))
            rec["gt_mask"].append(gt_mask.astype(np.float32)); rec["ego_status"].append(cap["ego_status"].reshape(-1)[:6])
            rec["cmd"].append(cap["cmd"]); rec["metric"].append(theirs); rec["valid"].append(valid)
            rec["box_counts"].append(cap["boxes"].shape[0]); rec["boxes"].append(cap["boxes"][:, :9].astype(np.float32))
            rec["attr"].append(cap["attr"].astype(np.float32))
        out = {}
        for key in PER_SAMPLE:
            out[key] = np.asarray(rec[key])
        out["token"] = out["token"].astype("U96"); out["folder"] = out["folder"].astype("U128")
        out["boxes"] = np.concatenate(rec["boxes"], 0) if rec["boxes"] else np.zeros((0, 9), np.float32)
        out["attr"] = np.concatenate(rec["attr"], 0) if rec["attr"] else np.zeros((0, 34), np.float32)
        fin = shard_path(a.out, k); tmp = fin[:-4] + ".tmp.npz"
        if a.parallel:
            # 수정(2026-11-17): 병렬 — PID 별 임시 이름, npz 를 마지막에(= 완료 표식) 올린다
            wp = os.path.join(a.out, f"shard_{k:04d}.warm.npz"); wt = f"{wp[:-4]}.tmp{os.getpid()}.npz"
            np.savez(wt, idx=np.asarray(warm["idx"], np.int64), modes=np.asarray(warm["modes"], np.float32).reshape(-1, 48, 6, 2),
                     raw_logits=np.asarray(warm["raw_logits"], np.float32).reshape(-1, 48),
                     plan=np.asarray(warm["plan"], np.float32).reshape(-1, 6, 2))
            os.replace(wt, wp)
            save_state(k)
            pj = os.path.join(a.out, f"shard_{k:04d}.par.json")
            json.dump({"shard": k, "range": [s0, s1], "warmup_start": w0, "warmup_frames": a.warmup_frames, "host": host,
                       "pid": os.getpid(), "gpu": cvd, "sec": round(time.time() - t_sh, 1), "finished": time.time()},
                      open(f"{pj}.tmp{os.getpid()}", "w"))
            os.replace(f"{pj}.tmp{os.getpid()}", pj)
            tmp = f"{fin[:-4]}.tmp{os.getpid()}.npz"
            np.savez(tmp, **out); os.replace(tmp, fin)
        else:
            np.savez(tmp, **out); os.replace(tmp, fin)
            save_state(k)
        el = time.time() - t0
        print(f"[샤드 {k + 1}/{len(shards)}] 색인 {s0}..{s1 - 1} | 누적 {st['n']} 표본 {el:.0f}s ({el / max(st['n'], 1):.3f}s/표본) "
              f"| 검사 {json.dumps(st)}", flush=True)
    if st["n_ref"]:
        st["mean_ref_diff"] = st["sum_ref_diff"] / st["n_ref"]
        if st["mean_ref_diff"] > a.ref_mean_tol:
            raise RuntimeError(f"results.pkl 과 평균 차 {st['mean_ref_diff']:.3f} m > {a.ref_mean_tol}")
    if a.parallel:
        # 수정(2026-11-17): 병렬 — 통계는 워커별 파일, [완료] 는 모든 샤드가 있을 때만(순차 체인의 완료 판정과 같은 뜻)
        json.dump(st, open(os.path.join(a.out, f"check_stats_par_{host}_{os.getpid()}.json"), "w"), indent=1)
        miss = [k for k in range(len(shards)) if not os.path.exists(shard_path(a.out, k))]
        if miss:
            print(f"[워커 끝] {a.out}: 이 워커 {st['n']} 표본, 아직 없는 샤드 {miss}", json.dumps(st))
            return
        print("[완료]", a.out, json.dumps(st))
        return
    json.dump(st, open(os.path.join(a.out, f"check_stats_from_shard{first}.json"), "w"), indent=1)
    print("[완료]", a.out, json.dumps(st))


if __name__ == "__main__":
    main()
