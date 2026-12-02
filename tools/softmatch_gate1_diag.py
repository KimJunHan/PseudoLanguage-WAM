# 수정(2026-11-24): 사용자 지시 "교사 확률 정합(soft_match) 본 학습 기동 전 사전 고정 관문 1 실행" — 새 진단 스크립트(읽기 전용, 학습·저장 없음).
#   학생 = 레이더 증류 2단계 EMA(results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill/iter_35160_ema.pth), 교사 = config 의 교사 그대로.
#   학습 config(train_e3_nuim_rdistill_softmatch.py)로 모델·train 데이터로더를 학습과 같은 경로로 만든다:
#     - 데이터로더 = mmdet3d_plugin/apis/mmdet_train.py 와 같은 build_dataloader 인자(GroupInBatchSampler, 8×6 스트림 그룹, seed 0, 증강 그대로).
#     - 학생 train 모드(IterBasedRunner 가 매 iter model.train() — GridMask 켬, BN 배치 통계(norm_eval=False), 드롭아웃 켬),
#       교사 eval 모드(_teacher_forward 가 매번 T.eval()). fp16: 학습 훅과 같은 wrap_fp16_model(fp16_enabled 표시만). cudnn_benchmark 는
#       결정적 설정을 위해 끈다(cudnn.deterministic, HIPAD_DAF_DETERMINISTIC=1 결정적 순전파 커널 — 순전파 값의 수식은 같고 합산 순서만 고정).
#     - MMDataParallel.train_step(학습과 같은 호출) 을 torch.no_grad 아래 부른다(역전파·optimizer 없음). 학습 때와 같은 순전파 경로
#       (교사 → 학생 → GT 손실 → 증류 손실)를 지나며, 증류 손실 함수에서 같은 교사 정답·같은 학생 출력으로 정합을 두 번 계산한다:
#       종전 = PerceptionDistillSparseDetector._assign(argmax 라벨 분류 비용), 새 = SoftMatchPerceptionDistillSparseDetector._assign(교사 확률 가중).
#   측정 q(클래스별, 층별): 학생 점수 > 0.5 인 질의(클래스 = 학생 argmax 클래스) 중 [미정합] 또는 [짝 교사 정답의 최대 클래스 확률 < 0.1] 인 비율.
#     누적은 200 배치 전체의 분자·분모 합. 검출 학생 점수 두 가지: (a) 분류 max sigmoid(정합 비용·기록 키가 보는 값),
#     (b) 평가 디코더와 같은 max sigmoid × sigmoid(centerness). 층 평균 = 6 층 q 의 산술 평균.
#   관문 1 통과 조건(사전 고정): 종전 차선 q ≥ .10 이고 종전 차선 q ≥ 2 × 종전 경계 q; 새 q ≤ .03(횡단보도·차선·경계·검출 pedestrian);
#     새 차선 q ≥ .10 이면 불통과. 판정은 기준(마지막 층·층 평균) × 검출 점수((a)·(b)) 네 조합 각각, 전체 통과 = 네 조합 모두 통과.
#   사용: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/softmatch_gate1_diag.py \
#           >> results/softmatch_gate1/log 2>&1
import argparse
import importlib
import json
import os
import sys
import time

sys.path.insert(0, ".")
import numpy as np
import torch

_orig_load = torch.load


def _load_compat(*a, **kw):   # tools/train.py 와 같은 호환(프로젝트 내부 체크포인트)
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)


torch.load = _load_compat

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmcv.runner import wrap_fp16_model  # noqa: E402
from mmdet.apis import set_random_seed  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.models import build_detector  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/nuscenes/v2_teacher/stage2/radar_distill/train_e3_nuim_rdistill_softmatch.py")
ap.add_argument("--student", default="results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill/iter_35160_ema.pth")
ap.add_argument("--batches", type=int, default=200)
ap.add_argument("--out", default="results/softmatch_gate1/gate1.json")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

t_start = time.time()
if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
    raise RuntimeError("결정적 설정: HIPAD_DAF_DETERMINISTIC=1 로 실행할 것")
if not os.path.exists(a.student):
    raise FileNotFoundError(a.student)
os.makedirs(os.path.dirname(a.out), exist_ok=True)

cfg = Config.fromfile(a.config)   # custom_imports → tools.softmatch_distill_register
importlib.import_module("projects.mmdet3d_plugin")   # tools/train.py 의 plugin_dir 경로와 같음
from projects.mmdet3d_plugin.models.loader.builder import build_dataloader  # noqa: E402
from projects.mmdet3d_plugin.models.common.box3d import CNS  # noqa: E402
from mmdet.models import DETECTORS  # noqa: E402

SM = DETECTORS.get("SoftMatchPerceptionDistillSparseDetector")
PD = DETECTORS.get("PerceptionDistillSparseDetector")
assert cfg.model.type == "SoftMatchPerceptionDistillSparseDetector" and issubclass(SM, PD)

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
set_random_seed(a.seed, deterministic=True)
print(f"[gate1] config {a.config}  학생 {a.student}  교사 {cfg.model.distill_teacher.checkpoint}  배치 {a.batches}  seed {a.seed}", flush=True)
print(f"[gate1] 학습 설정: samples_per_gpu {cfg.data.samples_per_gpu}, G {cfg.data.num_stream_groups}, fp16 {cfg.get('fp16')}, "
      f"use_grid_mask {cfg.model.use_grid_mask}, backbone norm_eval {cfg.model.img_backbone.get('norm_eval')}", flush=True)

model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
model.init_weights()
ck = torch.load(a.student, map_location="cpu")
sd = ck.get("state_dict", ck)
missing, unexpected = model.load_state_dict(sd, strict=False)
bufs = dict(model.named_buffers()); persistent = set(model.state_dict().keys())
bad_unexp = [k for k in unexpected if not (k in bufs and k not in persistent)]
if missing or bad_unexp:
    raise RuntimeError(f"학생 적재 불일치 missing={missing[:5]}({len(missing)}) unexpected={bad_unexp[:5]}({len(bad_unexp)})")
print(f"[gate1] 학생 적재: 키 {len(sd)}, missing 0, 비저장 버퍼 {len(unexpected)}", flush=True)

cfg.data.train.work_dir = os.path.dirname(a.out)
ds = build_dataset(cfg.data.train)
loader = build_dataloader(ds, cfg.data.samples_per_gpu, cfg.data.workers_per_gpu, 1, dist=False, seed=a.seed,
                          nonshuffler_sampler=dict(type="DistributedSampler"), runner_type=cfg.runner["type"],
                          num_stream_groups=int(cfg.data.get("num_stream_groups", 1)),
                          persistent_workers=cfg.data.get("persistent_workers", False),
                          prefetch_factor=cfg.data.get("prefetch_factor", 2))

dp = MMDataParallel(model.cuda(0), device_ids=[0])
if cfg.get("fp16", None) is not None:
    wrap_fp16_model(dp)      # 학습 훅(GradientCumulativeFp16OptimizerHook.before_run)과 같은 호출
dp.train()                   # IterBasedRunner.train 과 같음(교사는 하위 모듈 밖, _teacher_forward 가 eval)

MAP_CLS = list(cfg.data.train.map_classes)
DET_CLS = list(cfg.data.train.det_classes)
NL = None
# 누적: acc[(matching, task, variant)] = np.array (layers, classes, 3) = [분모, 미정합, 짝 교사 최대확률 < .1]
acc = {}
xcheck = {"det": [0.0, 0], "map": [0.0, 0]}   # 기록 키(새 정합·마지막 층·짝 질의만 분모) 배치 평균
mp_stats = {"n_match_det": 0, "n_match_map": 0, "batches": 0}


def accumulate(name, task, src, jobs, prob):
    nl = len(src["classification"])
    ncls = src["classification"][0].shape[-1]
    variants = ["cls"] + (["cls_x_cns"] if task == "det" else [])
    for var in variants:
        acc.setdefault((name, task, var), np.zeros((nl, ncls, 3), dtype=np.int64))
    for t, l, _, rows, gidx in jobs:
        if t != task:
            continue
        cls = src["classification"][l].float().flatten(0, 1).sigmoid()      # (B·Q, C)
        smax, sarg = cls.max(-1)
        junk = torch.ones_like(smax, dtype=torch.bool)                      # 미정합 = 참
        matched = torch.zeros_like(junk)
        matched[rows] = True
        junk[rows] = prob[gidx].max(-1).values < 0.1
        for var in variants:
            if var == "cls":
                sc = smax
            else:
                q = src["quality"][l]
                if q is None:
                    raise RuntimeError(f"검출 층 {l} 에 centerness 출력이 없다")
                sc = smax * q[..., CNS].float().flatten(0, 1).sigmoid()
            conf = sc > 0.5
            oh = torch.nn.functional.one_hot(sarg, ncls).bool()
            den = (oh & conf[:, None]).sum(0)
            unm = (oh & (conf & ~matched)[:, None]).sum(0)
            mj = (oh & (conf & matched & junk)[:, None]).sum(0)
            acc[(name, task, var)][l] += torch.stack([den, unm, mj], -1).cpu().numpy()


def hooked_distill_losses(model_outs, t):
    captured = {}

    def cap_assign(*args):
        captured["new"] = SM._assign(model, *args)
        return captured["new"]

    model._assign = cap_assign
    try:
        out = SM._distill_losses(model, model_outs, t)        # 학습 경로 그대로(새 정합 + 기록 키)
    finally:
        del model._assign
    det_out, map_out = model_outs[0], model_outs[1]
    pdet, pmap = model._pseudo_det(t), model._pseudo_map(t)
    old = PD._assign(model, det_out, map_out, pdet, pmap)    # 같은 교사 정답·같은 학생 출력에 종전 정합
    d_prob = pdet["prob"].flatten(0, 1); m_prob = pmap["prob"].flatten(0, 1)
    for name, jobs in (("old", old), ("new", captured["new"])):
        accumulate(name, "det", det_out, jobs, d_prob)
        accumulate(name, "map", map_out, jobs, m_prob)
        if name == "new":
            mp_stats["n_match_det"] += sum(int(j[3].numel()) for j in jobs if j[0] == "det")
            mp_stats["n_match_map"] += sum(int(j[3].numel()) for j in jobs if j[0] == "map")
    xcheck["det"][0] += float(out["distill_t_det_conf_junk_frac"]); xcheck["det"][1] += 1
    xcheck["map"][0] += float(out["distill_t_map_conf_junk_frac"]); xcheck["map"][1] += 1
    return out


model._distill_losses = hooked_distill_losses
t_loop = time.time()
with torch.no_grad():
    for i, batch in enumerate(loader):
        if i >= a.batches:
            break
        outputs = dp.train_step(batch, None)
        if not torch.isfinite(outputs["loss"]):
            raise FloatingPointError(f"배치 {i}: 손실이 유한하지 않다 {outputs['log_vars']}")
        mp_stats["batches"] += 1
        if (i + 1) % 20 == 0:
            el = time.time() - t_loop
            print(f"[gate1] 배치 {i + 1}/{a.batches}  {el:.0f}s  기록 키(새·마지막 층) det {xcheck['det'][0] / xcheck['det'][1]:.4f} "
                  f"map {xcheck['map'][0] / xcheck['map'][1]:.4f}  GPU 최대 메모리 {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                  flush=True)
if mp_stats["batches"] != a.batches:
    raise RuntimeError(f"배치 {mp_stats['batches']} < {a.batches}")


# ---------------- 집계·판정 ----------------
def table(name, task, var, names):
    A = acc[(name, task, var)]                                  # (L, C, 3)
    nl = A.shape[0]
    per_layer = []
    for l in range(nl):
        row = {}
        for c, cn in enumerate(names):
            den, unm, mj = (int(x) for x in A[l, c])
            row[cn] = dict(q=(unm + mj) / den if den else None, n_conf=den, n_unmatched=unm, n_matched_junk=mj)
        per_layer.append(row)
    last = per_layer[-1]
    mean = {}
    for cn in names:
        qs = [per_layer[l][cn]["q"] for l in range(nl)]
        mean[cn] = dict(q=None if any(q is None for q in qs) else float(np.mean(qs)), q_layers=qs,
                        n_conf_layers=[per_layer[l][cn]["n_conf"] for l in range(nl)])
    return dict(last_layer=last, layer_mean=mean, per_layer=per_layer)


res = {}
for name in ("old", "new"):
    res[name] = dict(map=table(name, "map", "cls", MAP_CLS),
                     det_cls=table(name, "det", "cls", DET_CLS),
                     det_cls_x_cns=table(name, "det", "cls_x_cns", DET_CLS))


def judge(basis, det_var):
    def q(name, group, cn):
        return res[name][group][basis][cn]["q"]
    dv = "det_" + det_var
    od, ob = q("old", "map", "divider"), q("old", "map", "boundary")
    new_vals = {f"map.{c}": q("new", "map", c) for c in MAP_CLS}
    new_vals["det.pedestrian"] = q("new", dv, "pedestrian")
    conds = {
        "old_divider_q>=.10": od is not None and od >= 0.10,
        "old_divider_q>=2*old_boundary_q": od is not None and ob is not None and od >= 2 * ob,
        **{f"new_{k}_q<=.03": (v is not None and v <= 0.03) for k, v in new_vals.items()},
        "new_divider_q<.10(아니면 교사 불일치 지배로 불통과)": new_vals["map.divider"] is not None and new_vals["map.divider"] < 0.10,
    }
    return dict(conditions=conds, passed=all(conds.values()),
                values=dict(old_divider=od, old_boundary=ob, **{f"new_{k}": v for k, v in new_vals.items()}))


verdicts = {f"{b}|det_{v}": judge(b, v) for b in ("last_layer", "layer_mean") for v in ("cls", "cls_x_cns")}
overall = all(v["passed"] for v in verdicts.values())
elapsed = time.time() - t_start
summary = dict(
    gate="softmatch gate 1", passed=overall, verdicts=verdicts, results=res,
    record_key_crosscheck=dict(det=xcheck["det"][0] / xcheck["det"][1], map=xcheck["map"][0] / xcheck["map"][1],
                               note="학습 기록 키(새 정합, 마지막 층, 분모 = 짝지어진 확신 질의만) 배치 평균"),
    conditions_of_run=dict(
        config=a.config, student=a.student, teacher=cfg.model.distill_teacher.checkpoint, batches=a.batches,
        samples_per_batch=cfg.data.samples_per_gpu, seed=a.seed, num_stream_groups=cfg.data.num_stream_groups,
        student_mode="train (GridMask·BN 배치 통계·드롭아웃 = 학습과 같음)", teacher_mode="eval (학습과 같음)",
        fp16="wrap_fp16_model (학습과 같음)", grad="torch.no_grad, 역전파·optimizer 없음",
        determinism="cudnn.deterministic=True, benchmark=False, HIPAD_DAF_DETERMINISTIC=1, set_random_seed(0)",
        score_threshold=0.5, junk_teacher_maxprob=0.1, class_of_query="학생 argmax 클래스",
        layer_mean="6 층 q 산술 평균", gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        n_matched_new_det=mp_stats["n_match_det"], n_matched_new_map=mp_stats["n_match_map"]),
    elapsed_s=elapsed, loop_s=time.time() - t_loop,
)
with open(a.out, "w") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)


def fmt(x):
    return "  -  " if x is None else f"{x:.3f}"


for basis in ("last_layer", "layer_mean"):
    print(f"\n[gate1] ==== 기준 {basis} ====")
    for group, names in (("map", MAP_CLS), ("det_cls", DET_CLS), ("det_cls_x_cns", DET_CLS)):
        print(f"[gate1] {group:14s} " + " ".join(f"{n[:10]:>10s}" for n in names))
        for name in ("old", "new"):
            r = res[name][group][basis]
            print(f"[gate1]   {name:3s} q       " + " ".join(f"{fmt(r[n]['q']):>10s}" for n in names))
        if basis == "last_layer":
            r = res["new"][group][basis]
            print(f"[gate1]   n(점수>.5) " + " ".join(f"{r[n]['n_conf']:>10d}" for n in names))
for k, v in verdicts.items():
    print(f"[gate1] 판정 {k}: {'통과' if v['passed'] else '불통과'} {v['conditions']}")
print(f"[gate1] 전체 판정: {'통과' if overall else '불통과'}  기록 키 교차 확인 det {summary['record_key_crosscheck']['det']:.4f} "
      f"map {summary['record_key_crosscheck']['map']:.4f}  소요 {elapsed:.0f}s (순전파 루프 {summary['loop_s']:.0f}s)  → {a.out}", flush=True)
