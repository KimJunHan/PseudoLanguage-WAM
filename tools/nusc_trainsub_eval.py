# 수정(2026-11-24): 사용자 지시 "train 분할에서만 판정(val 튜닝 금지) — 추적 후처리 선택·짧은 2단계 시험 평가" — 새 파일.
"""nuScenes **train 부분집합**(장면 scene_stride 번째마다 하나, tools/select_splat_rescore.py 와 같은 정의)에서 추론·평가한다.

단계
  infer : GPU(단일, GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만 — scripts/common.sh 규칙). 결정적 커널 필수(HIPAD_DAF_DETERMINISTIC=1),
          cudnn_benchmark=False 강제, seed 0, 배치 1, 데이터셋 순서 그대로(tools/test.py 비분산 경로와 같은 build·single_gpu_test).
          결과(검출·추적 ID·지도·모션·계획 전부)를 <out>/results.pkl(CPU 텐서)로, 실행 정보를 <out>/meta.json 으로 남긴다.
  eval  : CPU. nuScenes devkit 검출(mAP·NDS)·추적(AMOTA, 재연결 전/후)·지도(클래스별 AP, mAP) + 계획(L2·충돌, tools/eval_nusc_planning.py 그대로)
          + 추적 점수 분포(중앙값) → <out>/summary.json.

부분집합을 devkit 이 받게 하는 방법(devkit 은 분할 전체를 기대한다)
  (1) 부분집합 info pkl: results/nusc_trainsub/stride<S>/nuscenes_infos_train_s<S>.pkl — data/infos/nuscenes_infos_train.pkl 의 infos 중
      부분집합 표본만(순서·내용 그대로, metadata 그대로). 데이터셋·지도 GT(eval_config)·계획 평가가 이 pkl 을 쓴다(장면 전체가 연속이라
      시간 뱅크·미래 GT 박스(_get_fut_boxes)가 전체 train pkl 의 같은 표본과 같다).
  (2) devkit 분할 덮어쓰기: 평가하는 동안만 nuscenes.eval.common.loaders / nuscenes.eval.tracking.loaders 가 쓰는 create_splits_scenes 의
      'train' 항목을 부분집합 장면 이름으로 바꾼다(train_subset_split). devkit 파일은 고치지 않는다. 데이터셋 eval_split="train".
      devkit 이 예측 표본 = GT 표본을 단언하므로(DetectionEval·TrackingEval) 부분집합 밖 표본이 섞이면 멈춘다.
  모션(minADE) 평가는 하지 않는다(판정 지표 아님, 모션 평가기의 별도 분할 함수까지 덮어쓰지 않으려고).
사용
  CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/nusc_trainsub_eval.py infer <test_cfg> <ckpt> --out <dir>
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/nusc_trainsub_eval.py eval --out <dir>
"""
import argparse
import contextlib
import fcntl
import functools
import hashlib
import importlib
import json
import os
import pickle
import subprocess
import sys
import time

import numpy as np

TRAIN_PKL = "data/infos/nuscenes_infos_train.pkl"
SUBSET_ROOT = "results/nusc_trainsub"
TRACK_EXCLUDE = ("barrier", "traffic_cone", "construction_vehicle")   # NuScenes3DDataset.TRACKING_EXCLUDE 와 같음
EVAL_HOOK_KEYS = ("interval", "tmpdir", "start", "gpu_collect", "save_best", "rule")   # tools/test.py 가 지우는 키


# ---------------------------------------------------------------- 부분집합
def subset_indices(infos, stride):
    """tools/select_splat_rescore.py subset_indices 와 같은 정의(그 함수를 그대로 부른다)."""
    from tools.select_splat_rescore import subset_indices as f
    return f(infos, stride)


def ensure_subset(stride, data_root="data/nuscenes"):
    """부분집합 pkl·장면 목록을 만들거나(없으면) 검사한다(있으면). 반환: (pkl 경로, 장면 이름 목록)."""
    d = os.path.join(SUBSET_ROOT, f"stride{stride}")
    os.makedirs(d, exist_ok=True)
    pkl = os.path.join(d, f"nuscenes_infos_train_s{stride}.pkl")
    mj = os.path.join(d, "subset_meta.json")
    st = os.stat(TRAIN_PKL)
    src = dict(path=os.path.realpath(TRAIN_PKL), size=st.st_size, mtime=int(st.st_mtime))
    with open(os.path.join(d, ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)            # 동시 실행(갈래 4 개)이 같은 pkl 을 만들 때 한 번만
        if os.path.exists(pkl) and os.path.exists(mj):
            m = json.load(open(mj))
            if m["source"] != src or m["stride"] != stride:
                raise SystemExit(f"{pkl} 은 다른 원본/stride 로 만든 것({m['source']}) — 지우지 말고 원인 확인")
            return pkl, m["scene_names"]
        data = pickle.load(open(TRAIN_PKL, "rb"))
        infos = data["infos"]
        idx = subset_indices(infos, stride)
        sub = [infos[i] for i in idx]
        version = data["metadata"]["version"]
        scenes = {s["token"]: s["name"] for s in json.load(open(os.path.join(data_root, version, "scene.json")))}
        toks = []
        for x in sub:
            if not toks or toks[-1] != x["scene_token"]:
                toks.append(x["scene_token"])
        if len(set(toks)) != len(toks):
            raise RuntimeError("부분집합 장면이 연속되지 않는다(원본 pkl 순서 확인)")
        names = [scenes[t] for t in toks]
        from nuscenes.utils.splits import create_splits_scenes
        if not set(names) <= set(create_splits_scenes()["train"]):
            raise RuntimeError("부분집합 장면이 devkit train 분할에 없다 — val 섞임 의심")
        tmp = pkl + ".tmp"
        pickle.dump(dict(infos=sub, metadata=data["metadata"]), open(tmp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, pkl)
        h = hashlib.sha256("\n".join(x["token"] for x in sub).encode()).hexdigest()
        json.dump(dict(source=src, stride=stride, n_samples=len(sub), n_scenes=len(names), scene_names=names,
                       scene_tokens=toks, src_indices=idx, token_sha256=h), open(mj, "w"))
        print(f"[subset] {pkl}: 장면 {len(names)} / 표본 {len(sub)}")
        return pkl, names


@contextlib.contextmanager
def train_subset_split(scene_names):
    """평가 동안만 devkit 의 'train' 분할 = 부분집합 장면. 끝나면 되돌린다."""
    import nuscenes.eval.common.loaders as L1
    import nuscenes.eval.tracking.loaders as L2
    from nuscenes.utils import splits as S
    orig = S.create_splits_scenes
    names = list(scene_names)
    full_train = set(orig()["train"])
    if not set(names) <= full_train:
        raise RuntimeError("부분집합 장면이 devkit train 분할에 없다")

    def patched(verbose=False):
        d = dict(orig(verbose))
        d["train"] = list(names)
        return d
    saved = (L1.create_splits_scenes, L2.create_splits_scenes)
    L1.create_splits_scenes = patched
    L2.create_splits_scenes = patched
    try:
        yield
    finally:
        L1.create_splits_scenes, L2.create_splits_scenes = saved


def write_subset_cfg(out, test_cfg, subset_pkl):
    """평가 config 를 상속하고 test 데이터·지도 GT 를 부분집합 pkl 로, 평가 분할을 train 으로, 모션 평가를 끈 config 파일."""
    p = os.path.join(out, "trainsub_cfg.py")
    s = (f"# 수정(2026-11-24): tools/nusc_trainsub_eval.py 가 만든 파일 — train 부분집합 평가용(손으로 고치지 말 것)\n"
         f"_base_ = [{os.path.abspath(test_cfg)!r}]\n"
         f"data = dict(test=dict(ann_file={os.path.abspath(subset_pkl)!r}, eval_split='train'))\n"
         f"evaluation = dict(eval_config=dict(ann_file={os.path.abspath(subset_pkl)!r}), eval_mode=dict(with_motion=False))\n")
    open(p, "w").write(s)
    return p


def setup_cfg(cfg_path, cfg_options=None):
    from mmcv import Config
    cfg = Config.fromfile(cfg_path)
    if cfg_options:
        cfg.merge_from_dict(cfg_options)
    if cfg.get("custom_imports", None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg["custom_imports"])
    base = os.path.dirname(cfg.plugin_dir).replace("/", ".")
    importlib.import_module(base)
    return cfg, base


def to_cpu(x):
    import torch
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_cpu(v) for v in x)
    return x


def load_results(path):
    """results.pkl 읽기(CUDA 텐서가 들어 있어도 CPU 로 — tools/eval_nusc_planning.py 와 같은 방법)."""
    import torch
    tl = torch.load
    torch.load = functools.partial(tl, map_location="cpu", weights_only=False)
    try:
        return pickle.load(open(path, "rb"))
    finally:
        torch.load = tl


def check_gpu_rule():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not (cvd and cvd.isdigit() and (cvd != "0" or os.environ.get("HIPAD_ALLOW_GPU0") == "1")):
        raise SystemExit("단일 GPU 지정 필요, GPU0 은 HIPAD_ALLOW_GPU0=1 일 때만(scripts/common.sh 규칙)")


# ---------------------------------------------------------------- infer
def cmd_infer(a):
    check_gpu_rule()
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("결정적 추론 필요: HIPAD_DAF_DETERMINISTIC=1")
    import torch
    from mmcv import DictAction  # noqa: F401
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed, single_gpu_test
    from mmdet.datasets import build_dataset
    from mmdet.datasets import build_dataloader as build_dataloader_origin
    from mmdet.models import build_detector
    os.makedirs(a.out, exist_ok=True)
    res_p, meta_p = os.path.join(a.out, "results.pkl"), os.path.join(a.out, "meta.json")
    if os.path.exists(meta_p) and os.path.exists(res_p):
        m = json.load(open(meta_p))
        if (m["checkpoint"] != os.path.realpath(a.checkpoint) or m["scene_stride"] != a.scene_stride
                or m["cfg_options"] != (a.cfg_options or {}) or m["smoke"] != bool(a.max_samples)):
            raise SystemExit(f"{a.out} 은 다른 체크포인트/설정의 기록({m['checkpoint']}) — 다른 --out 을 쓸 것")
        print(f"[완료] {res_p} 이미 있음(같은 체크포인트·설정)"); return
    subset_pkl, names = ensure_subset(a.scene_stride)
    cfg_path = write_subset_cfg(a.out, a.config, subset_pkl)
    opts = dict(a.cfg_options or {})
    if opts.get("cudnn_benchmark", False):
        raise SystemExit("cudnn_benchmark=True 는 허용하지 않는다(결정적 추론)")
    opts["cudnn_benchmark"] = False
    cfg, base = setup_cfg(cfg_path, opts)
    D = importlib.import_module(base + ".ops.deformable_aggregation")
    D._daf_det_forward()
    if not any("daf_det" in k for k in sys.modules):
        raise RuntimeError("daf_det 확장이 import 되지 않았다")
    torch.backends.cudnn.benchmark = False
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    if cfg.data.test.pop("samples_per_gpu", 1) != 1:
        raise SystemExit("samples_per_gpu 1 만(순차 추론)")
    if cfg.data.test.get("eval_split") != "train" or not cfg.data.test.ann_file.endswith(f"_train_s{a.scene_stride}.pkl"):
        raise SystemExit("train 부분집합이 아니다 — val 로 고르지 않는다")
    set_random_seed(0, deterministic=False)          # tools/test.py 기본(--seed 0)과 같음
    cfg.data.test.work_dir = a.out
    ds = build_dataset(cfg.data.test)
    n = len(ds) if not a.max_samples else a.max_samples
    if a.max_samples:
        ds.data_infos = ds.data_infos[:a.max_samples]   # 스모크 전용(meta 에 smoke 표시, eval 이 거부)
    loader = build_dataloader_origin(ds, samples_per_gpu=1, workers_per_gpu=cfg.data.workers_per_gpu, dist=False, shuffle=False)
    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load
    torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, a.checkpoint, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0])
    t0 = time.time()
    outputs = single_gpu_test(model, loader)
    if len(outputs) != n:
        raise RuntimeError(f"출력 {len(outputs)} != 표본 {n}")
    outputs = to_cpu(outputs)
    pickle.dump(outputs, open(res_p + ".tmp", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(res_p + ".tmp", res_p)
    json.dump(dict(checkpoint=os.path.realpath(a.checkpoint), config=a.config, subset_cfg=cfg_path, subset_pkl=subset_pkl,
                   scene_stride=a.scene_stride, n=n, n_scenes=len(names), cfg_options=a.cfg_options or {},
                   smoke=bool(a.max_samples), daf_deterministic=True, cudnn_benchmark=False, seed=0,
                   seconds=round(time.time() - t0, 1), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                   tool="tools/nusc_trainsub_eval.py infer"), open(meta_p, "w"), indent=1)
    print(f"[완료] {res_p}: 표본 {n} ({time.time() - t0:.0f}s)")


# ---------------------------------------------------------------- eval
def load_run(out, allow_smoke=False):
    """meta·부분집합 config·데이터셋·결과를 읽는다(CPU)."""
    from mmdet.datasets import build_dataset
    m = json.load(open(os.path.join(out, "meta.json")))
    if m["smoke"] and not allow_smoke:
        raise SystemExit("스모크 기록(--max_samples)으로는 판정하지 않는다")
    _, names = ensure_subset(m["scene_stride"])
    cfg, _ = setup_cfg(m["subset_cfg"])
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", None)
    ds = build_dataset(cfg.data.test)
    res = load_results(os.path.join(out, "results.pkl"))
    if m["smoke"]:
        ds.data_infos = ds.data_infos[:len(res)]
    if len(res) != len(ds.data_infos):
        raise RuntimeError(f"결과 {len(res)} != 부분집합 표본 {len(ds.data_infos)}")
    return m, cfg, ds, res, names


def score_stats(ds, res, thr=0.2):
    """추적 평가에 들어가는 상자(추적 클래스, 점수 ≥ thr)의 점수 분포 + 문턱 없는 분포(참고)."""
    import torch
    kept, allv = [], []
    for r in res:
        p = r["img_bbox"]
        s, lab = p["scores_3d"], p["labels_3d"]
        s = s.numpy() if torch.is_tensor(s) else np.asarray(s)
        lab = lab.numpy() if torch.is_tensor(lab) else np.asarray(lab)
        ok = np.array([0 <= int(l) < len(ds.det_classes) and ds.det_classes[int(l)] not in TRACK_EXCLUDE for l in lab], bool)
        allv.append(s[ok]); kept.append(s[ok & (s >= thr)])
    k, al = np.concatenate(kept), np.concatenate(allv)
    return dict(score_median=float(np.median(k)), score_mean=float(k.mean()), n_boxes=int(k.size), threshold=thr,
                score_median_all=float(np.median(al)), score_p90_all=float(np.percentile(al, 90)), n_boxes_all=int(al.size))


def cmd_eval(a):
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    m, cfg, ds, res, names = load_run(a.out)
    ev_dir = os.path.join(a.out, "eval")
    os.makedirs(ev_dir, exist_ok=True)
    kw = cfg.get("evaluation", {}).copy()
    for k in EVAL_HOOK_KEYS:
        kw.pop(k, None)
    kw.pop("jsonfile_prefix", None)
    em = kw["eval_mode"]
    assert em["with_motion"] is False and em["with_det"] and em["with_map"] and em["with_tracking"], em
    t0 = time.time()
    with train_subset_split(names):
        metrics = ds.evaluate(res, jsonfile_prefix=ev_dir, metric=["bbox"], **kw)
    json.dump({k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in metrics.items()},
              open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    plan_p = os.path.join(a.out, "planning.json")
    subprocess.run([sys.executable, "tools/eval_nusc_planning.py", m["subset_cfg"], os.path.join(a.out, "results.pkl"),
                    "--out", plan_p], check=True)
    P = json.load(open(plan_p))
    sc = score_stats(ds, res, float(em.get("tracking_threshold", 0.2)))
    summ = dict(checkpoint=m["checkpoint"], split="train", scene_stride=m["scene_stride"], n=len(res), n_scenes=len(names),
                det_mAP=metrics["mAP"], NDS=metrics["NDS"], map_mAP=metrics["mAP_normal"],
                ped_crossing=metrics["ped_crossing"], divider=metrics["divider"], boundary=metrics["boundary"],
                AMOTA=metrics["tracking/amota"], AMOTP=metrics["tracking/amotp"],
                AMOTA_raw=metrics.get("tracking_raw/amota"), tracking_threshold=em.get("tracking_threshold"),
                tracking_relink=em.get("tracking_relink"), **sc,
                L2_avg=P["L2"]["avg"], L2_1s=P["L2"]["1s"], L2_2s=P["L2"]["2s"], L2_3s=P["L2"]["3s"],
                col_avg=P["obj_box_col"]["avg"], plan_n_eval=P["n_eval"], eval_seconds=round(time.time() - t0, 1))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print("[요약]", json.dumps(summ, ensure_ascii=False))


def parse():
    from mmcv import DictAction
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("infer")
    d.add_argument("config"); d.add_argument("checkpoint"); d.add_argument("--out", required=True)
    d.add_argument("--scene_stride", type=int, default=4)
    d.add_argument("--max_samples", type=int, default=0, help=">0 이면 처음 N 표본만 — 도구 시험 전용(smoke 표시, eval 거부)")
    d.add_argument("--cfg-options", nargs="+", action=DictAction, default=None)
    e = sub.add_parser("eval")
    e.add_argument("--out", required=True)
    return ap.parse_args()


if __name__ == "__main__":
    sys.path.insert(0, ".")
    a = parse()
    cmd_infer(a) if a.cmd == "infer" else cmd_eval(a)
