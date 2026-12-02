# 수정(2026-11-12): B2D GRPO 롤아웃 경로 공용 모듈 — 새 파일. NAVSIM tools/navsim/grpo/rollout.py(무수정)의 B2D 판.
"""B2D GRPO 롤아웃 경로(학습 루프·관문 덤프가 같이 쓴다). hipad_bw env, GPU.

모델: 모델 config(MODEL_CFG = configs/b2d/v2_teacher/stage2/mcmc_sft/sft_mcmc.py — 2단계 구조 + SFT 정답 키) + NAVSIM 과 같은 디코더 플래그
  force_stream_groups / plan_grad_isolation / plan_diffusion.infer_noise_broadcast(이미 소스에 적용됨, 기본 끔).
  bc_target="sft"(NAVSIM vz0_b32 결정 U8 과 같음): L_BC 의 ("temp","2hz") 정답 = MCMC SFT 정답(SparseOneDecoderB2DSFT.plan_sft_key_multi).
  bc_target="gt": plan_sft_key_multi·plan_sft_target_file 을 끈다(2단계 계획 손실 그대로).
  model.eval() 전체, fp16 wrap(tools/test.py 와 같음), 체크포인트 엄격 적재(NAVSIM rollout.strict_load).
계획 구조(B2D): 앵커 묶음 10 개, 명령 1, 모드 48. temp·spat 묶음 4 개는 같은 정렬 쿼리(align_query)에서 같은 분류 가지
  (plan_cls_branch)를 써 원시 logit 이 묶음 사이에 같다(models/decoder/split_refine/plan_refine.py). 배포 select 는
  ① rescore 로 ("temp","2hz") 묶음 점수만 바꾸고 ② 선택은 anchor_refer = ("spat","2m") 묶음 점수의 argmax 로 한다 — 즉 rescore 는 선택에
  영향이 없다(models/head/motion_planning/plan_decoder.py select). 평가 궤적 plan_temp_2hz = ("temp","2hz") 회귀[선택 모드].
  그래서 여기서는 sel_logit = ("spat","2m") 묶음 원시 logit (B,48), mu48 = ("temp","2hz") 회귀 누적 (B,48,6,2) 를 낸다.
데이터: data.train(Bench2DriveSFTDataset, train 분할, GroupInBatchSampler·스트림 그룹 4) + **평가 파이프라인**(data.test.pipeline:
  광도 왜곡·깊이·점군·지도 벡터화 없음, BEVObjectRangeFilter → 평가기와 같은 물체 집합)에 Collect 키만 더한다(계획 손실 정답·SFT 키·
  stream_group). 증강은 test 분기 값(결정적, numpy RNG 소비 없음 — NAVSIM 과 같은 감싸기).
"""
import copy
import importlib
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parents[2]
_NAV = ROOT / "tools" / "navsim" / "grpo"
for p in (str(HERE), str(_NAV)):
    if p not in sys.path:
        sys.path.insert(0, p)
import rollout as NRO  # noqa: E402  (tools/navsim/grpo/rollout.py — strict_load·to_device·forward_heads·SeqSubset·build_rl_loader·token_hash 재사용)

T = 6
N_MODE = 48
SEL_TYPE = ("spat", "2m")
EVAL_TYPE = ("temp", "2hz")
EXTRA_KEYS = ["gt_ego_fut_trajs_5hz", "gt_ego_fut_masks_5hz", "gt_ego_spat_trajs_2m", "gt_ego_spat_masks_2m",
              "gt_ego_spat_trajs_5m", "gt_ego_spat_masks_5m", "ego_status_mask"]
RL_META = ["T_global", "T_global_inv", "timestamp", "scene_token", "token", "stream_group"]
TRAINABLE = NRO.TRAINABLE        # NAVSIM 설계 §9.7 학습 대상(계획 경로만) — 디코더 격리 검사(_GRPO_PLAN_PARAM)와 같은 목록


def load_model_cfg(path, bc_target="sft", flags=True):
    from mmcv import Config
    cfg = Config.fromfile(path)
    if cfg.get("custom_imports", None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg["custom_imports"])
    importlib.import_module(os.path.dirname(cfg.plugin_dir).replace("/", "."))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    dh = cfg.model.head.onedecoder_head
    if flags:
        dh.force_stream_groups = True
        dh.plan_grad_isolation = True
        pd = dh.get("plan_diffusion", None)
        if pd is None:
            raise RuntimeError("모델 config 에 plan_diffusion 이 없다 — 확산 계획기 전제 위반")
        pd.infer_noise_broadcast = True
    if bc_target == "gt":
        if dh.get("plan_sft_key_multi", None) is not None:
            dh.plan_sft_key_multi = None
        cfg.data.train.pop("plan_sft_target_file", None)
    elif bc_target == "sft":
        if dh.get("type") != "SparseOneDecoderB2DSFT" or not dh.get("plan_sft_key_multi"):
            raise RuntimeError(f"bc_target='sft' 인데 모델 config 디코더가 SFT 판이 아니다({dh.get('type')}) — sft_mcmc.py 계열을 쓸 것")
        if not cfg.data.train.get("plan_sft_target_file"):
            raise RuntimeError("bc_target='sft' 인데 data.train.plan_sft_target_file 이 없다")
    else:
        raise ValueError(f"bc_target {bc_target} — gt|sft")
    return cfg


def build_rl_model(cfg, ckpt_path, device="cuda:0"):
    import torch  # noqa: F401
    from mmcv.runner import wrap_fp16_model
    from mmdet.models import build_detector
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    dec = model.head.onedecoder_head
    need = [("force_stream_groups", dec), ("plan_grad_isolation", dec), ("infer_noise_broadcast", dec.plan_diffusion)]
    miss = [n for n, o in need if not hasattr(o, n)]
    if miss:
        raise RuntimeError(f"모델 소스에 GRPO 플래그 {miss} 가 없다")
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    meta = NRO.strict_load(model, ckpt_path)
    model = model.to(device).eval()
    if not dec.is_init_bank_list:
        dec.init_instance_bank_list()
    pdec = dec.plan_decoder
    types = [tuple(t) for t in pdec.anchor_types]
    if EVAL_TYPE not in types or tuple(pdec.anchor_refer) != SEL_TYPE:
        raise RuntimeError(f"앵커 묶음 {types}, refer {pdec.anchor_refer} — B2D 구조(평가 temp 2hz, 선택 spat 2m) 가정")
    if pdec.ego_fut_cmd != 1 or pdec.ego_fut_ts != T or pdec.ego_fut_mode != N_MODE:
        raise RuntimeError(f"cmd {pdec.ego_fut_cmd}, ts {pdec.ego_fut_ts}, mode {pdec.ego_fut_mode} — 1/6/48 가정")
    if getattr(pdec, "rescore_mode", "box") == "splat":
        raise RuntimeError("rescore_mode splat — 이 경로는 원 rescore(선택 무영향) 가정")
    if not getattr(model.head, "evaluate_bench2dive", False):
        raise RuntimeError("head.evaluate_bench2dive 꺼짐 — B2D 평가기 경로가 아니다")
    if dec.num_stream_groups <= 1:
        raise RuntimeError("num_stream_groups ≤ 1")
    model._grpo_meta = meta
    return model


def select_trainable(model):
    return NRO.select_trainable(model)


_WRAP_REGISTERED = False


def _register_wrap():
    """# 수정(2026-11-12): 평가 파이프라인은 samples_per_gpu=1(tools/test.py) 이라 gt_attr_labels(물체 수 K 가변)를 DataContainer 로 감싸지 않는다
    → 배치 8 로 묶으면 default_collate 가 (K,34) 를 쌓다 실패(GPU0 스모크 실측: [2,34] vs [14,34]). 원인 자리(파이프라인 출력 형식)에서
    학습 파이프라인의 다른 가변 키(gt_map_pts 등, NuScenesSparse4DAdaptor)와 같은 방식 DC(stack=False) 로 감싼다. 값은 그대로."""
    global _WRAP_REGISTERED
    if _WRAP_REGISTERED:
        return
    from mmcv.parallel import DataContainer as DC
    from mmdet.datasets.builder import PIPELINES
    from mmdet.datasets.pipelines import to_tensor

    @PIPELINES.register_module(force=True)
    class B2DGRPOWrapVarLen:
        KEYS = ("gt_attr_labels",)

        def __call__(self, d):
            for k in self.KEYS:
                if k in d and not isinstance(d[k], DC):
                    d[k] = DC(to_tensor(np.asarray(d[k], np.float32)), stack=False, cpu_only=False)
            return d
    _WRAP_REGISTERED = True


def rl_dataset_cfg(cfg, bc_target="sft", ann_file=None, ego_input_file=None, sft_file=None):
    ds = copy.deepcopy(cfg.data.train)
    pipe = [copy.deepcopy(p) for p in cfg.data.test.pipeline]
    col = [p for p in pipe if p["type"] == "Collect"]
    if len(col) != 1:
        raise RuntimeError("평가 파이프라인에 Collect 가 하나여야 한다")
    keys = list(col[0]["keys"])
    for k in ("gt_bboxes_3d", "gt_attr_labels", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz", "ego_input"):
        if k not in keys:
            raise RuntimeError(f"평가 파이프라인 Collect 에 {k} 가 없다")
    keys += [k for k in EXTRA_KEYS if k not in keys]
    if bc_target == "sft":
        keys.append("gt_ego_plan_sft_2hz")
    col[0]["keys"] = keys
    col[0]["meta_keys"] = list(RL_META)
    _register_wrap()
    pipe.insert(pipe.index(col[0]), dict(type="B2DGRPOWrapVarLen"))   # 수정(2026-11-12): 가변 길이 키 배치 묶기(_register_wrap 참고)
    ds.pipeline = pipe
    if ann_file is not None:
        ds.ann_file = ann_file
    if ego_input_file is not None:
        ds.ego_input_file = ego_input_file
    if sft_file is not None:
        ds.plan_sft_target_file = sft_file
    return ds


def build_rl_dataset(cfg, bc_target="sft", select="all", ann_file=None, ego_input_file=None, sft_file=None, allow_val=False):
    from mmdet.datasets import build_dataset
    dcfg = rl_dataset_cfg(cfg, bc_target, ann_file, ego_input_file, sft_file)
    if not allow_val and not os.path.basename(dcfg.ann_file).endswith("_train.pkl"):
        raise RuntimeError(f"ann_file {dcfg.ann_file} — GRPO 롤아웃은 train 분할 전용(val 은 스모크만)")
    ds = build_dataset(dcfg)
    orig = ds.get_augmentation

    def det_aug():                       # test 분기(결정적) 값 — rot 0, flip 없음, 중앙 crop
        ds.test_mode = True
        try:
            return orig()
        finally:
            ds.test_mode = False
    ds.get_augmentation = det_aug
    keep = scene_select(ds.data_infos, select)
    return ds if keep is None else NRO.SeqSubset(ds, keep)


def scene_select(infos, rule):
    """'all' | 'hash_mod:m:r'(folder 해시 % m == r) | 'hash_first:N'(folder 해시 순 첫 N 개) → 프레임 색인 목록."""
    if rule == "all":
        return None
    by = {}
    for i, inf in enumerate(infos):
        by.setdefault(inf["folder"], []).append(i)
    if rule.startswith("hash_mod:"):
        _, m, r = rule.split(":")
        sc = [s for s in by if NRO.token_hash(s) % int(m) == int(r)]
    elif rule.startswith("hash_first:"):
        sc = sorted(by, key=NRO.token_hash)[:int(rule.split(":")[1])]
    else:
        raise ValueError(f"scene_select {rule}")
    return sorted(i for s in sc for i in by[s])


def build_rl_loader(ds, batch, groups, workers, seed, fast_forward=0):
    return NRO.build_rl_loader(ds, batch, groups, workers, seed, fast_forward)


def to_device(batch, dev):
    return NRO.to_device(batch, dev)


def forward_heads(det, data, grad):
    return NRO.forward_heads(det, data, grad)


def plan_bundle(det, outs):
    """→ sel_logit (B,48) 원시(그래프 유지), mu48 (B,48,6,2) ("temp","2hz") 누적(그래프 유지). decode 와 같은 변환(명령 1 개)."""
    pdec = det.head.onedecoder_head.plan_decoder
    plan_out = outs[3]
    pred, cls = plan_out["prediction"][-1], plan_out["classification"][-1]
    B = cls.shape[0]
    regs = list(pred.chunk(chunks=pdec.num_group, dim=2))
    clss = list(cls.chunk(chunks=pdec.num_group, dim=2))
    types = [tuple(t) for t in pdec.anchor_types]
    i_e, i_s = types.index(EVAL_TYPE), types.index(SEL_TYPE)
    mu = regs[i_e].reshape(B, 1, -1, T, 2).cumsum(dim=-2)[:, 0]
    sel = clss[i_s].reshape(B, 1, -1)[:, 0]
    if mu.shape[1] != N_MODE or sel.shape[1] != N_MODE:
        raise RuntimeError(f"모드 수 {mu.shape} {sel.shape}")
    return sel, mu


def _item(x, b):
    import torch
    v = x[b] if isinstance(x, (list, tuple)) else x[b]
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu()
        return v.numpy()
    return np.asarray(v)


def frame_eval_inputs(data, b):
    """평가기 입력(프레임 b): (gt_traj (6,2) 누적 f64, valid bool, boxes (K,9) remap 뒤, attr (K,34)). sparse_head.compute_planner_metric_stp3 와 같은 값."""
    from b2d_reward import remap_eval_boxes
    gt_d = _item(data["gt_ego_fut_trajs_2hz"], b).astype(np.float64).reshape(-1, 2)[:T]
    gm = _item(data["gt_ego_fut_masks_2hz"], b).reshape(-1)[:T]
    valid = bool((gm == 1).all())
    boxes = _item(data["gt_bboxes_3d"], b)
    if hasattr(boxes, "tensor"):
        boxes = boxes.tensor.numpy()
    attr = _item(data["gt_attr_labels"], b).reshape(-1, 34)
    boxes = np.asarray(boxes, np.float64)
    # 수정(2026-11-12): 검토 A — reshape 로 상자·속성 개수 불일치를 숨기지 않는다
    assert boxes.shape[0] == len(attr), f"상자 {boxes.shape} 와 속성 {attr.shape} 개수 불일치"
    if not len(attr):
        boxes = np.zeros((0, 9))
    return gt_d.cumsum(0), valid, remap_eval_boxes(boxes) if len(boxes) else np.zeros((0, 9), np.float32), attr.astype(np.float32)
