# 수정(2026-11-17): 사용자 지시(교사 토큰 3D 탐침 결과 뒤) — 5 일 체인 전에 몇 시간짜리 **파일럿**으로 가능성을 먼저 본다.
#   탐침(docs/teacher3d_probe_20261117.md): 캐시 토큰은 LiDAR 급 점유를 거의 담지 않고(자차 상태 대비 AUROC +0.015), 레이더 속도는
#   없다(R² ≤ 0.02). 섹터별 빈 공간 거리(R² 0.51)와 가까운 물체 일부만 있다 → 언어만 읽는 생성기(변형 B)는 사전 분포만 배울 가능성이 크다.
#   파일럿: LaQ-AD 최종 nuScenes 모델(MCMC SFT 시드 0 EMA)을 **동결**하고, 가상 센서 생성기만 train 에서 몇 천 step 학습한 뒤
#   val 전체에서 실제 LiDAR/레이더 대비 지표(점유 IoU·AUROC, 높이 MAE, 레이더 속도 EPE·시선 속도 MAE, 방위별 첫 물체 거리)를 낸다.
#   한 프로세스·한 데이터 흐름에서 입력만 다른 생성기 4 개를 같은 배치로 동시에 학습한다(자료 읽기·백본 계산 공유, 비교 공정):
#     language        : 동결 모델의 언어 K/V(QwenTokenAttn 사영 + 유형 임베딩 뒤, 디코더가 보는 그대로 2,369 토큰)만 — 변형 B
#     language_camera : 언어 K/V + 동결 백본·FPN stride 32 카메라 토큰 1,056 개 — 변형 C
#     camera          : 카메라 토큰만(언어 없음) — C 에서 카메라 몫을 가르는 참고
#     ego             : 자차 상태 10 차원 + 주행 명령 3 차원 → MLP → 토큰 8 개만 — 탐침의 "자차 상태만" 기준선과 같은 입력
#   기준선(학습 없음): train 칸별 사전 분포(prior_train.npz), 언어 섞기 — language 생성기에 **다른 장면**의 val 표본 언어를 넣은 값.
#     수정(2026-11-17, 파일럿 검토 A 지적): 종전에는 순서대로 읽는 val 배치 안에서 torch.roll 로 이웃 표본 언어를 넣어, 같은 장면의
#     약 0.5 s 떨어진 프레임 언어가 들어갔다(통제가 되지 못함). 이제 val 전체에 고정 난수 순열(seed)로 표본마다 다른 장면의 기증 표본을
#     미리 정하고, 기증 표본의 언어 캐시를 별도 로더로 같은 순서로 읽는다(매 배치 토큰·장면 확인). 크기 1 배치도 건너뛰지 않는다.
#   생성기 구조·손실은 본 학습 config(configs/nuscenes/pseudo_sensor/e3_nuim/stage1/train.py 의 pseudo_sensor)와 같다.
#   자료: LaQ-AD 평가 파이프라인(증강 없음) + 정답 읽기. train 은 복원 추출 무작위 표본.
#   사용: CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. python tools/pseudo_sensor/pilot.py --out results/pseudo_sensor_pilot_20261117
import argparse
import json
import math
import os
import sys
import time
from functools import partial

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.getcwd())
_orig_load = torch.load


def _load(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)


torch.load = _load

import projects.mmdet3d_plugin  # noqa: F401,E402
import tools.pseudo_sensor_register  # noqa: F401,E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import collate, scatter  # noqa: E402
from mmcv.runner import wrap_fp16_model  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.models import build_detector  # noqa: E402

from projects.mmdet3d_plugin.models.pseudo_sensor import PseudoSensorMetric  # noqa: E402
from projects.mmdet3d_plugin.models.pseudo_sensor.generator import PseudoSensorBEVGenerator  # noqa: E402

try:
    from projects.mmdet3d_plugin.ops import feature_maps_format
except Exception:
    feature_maps_format = None

VARIANTS = ("language", "language_camera", "camera", "ego")
CAM_VARIANTS = ("language_camera", "camera")



def load_checked(model, path):
    """체크포인트 적재: 빠진 키는 0 개여야 하고, 남는 키는 모델의 비영속 버퍼(mmcv save_checkpoint 가 _buffers 를 그대로 저장해
    생기는 것 — 예: plan_diffusion.sqrt_ab)만 허용한다. tools/test.py(strict=False)와 같은 결과를 조용한 누락 없이 보장한다."""
    ck = torch.load(path, map_location="cpu")
    sd = ck.get("state_dict", ck)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bufs = {n for n, _ in model.named_buffers()}
    bad = [k for k in unexpected if k not in bufs]
    if missing or bad:
        raise RuntimeError(f"체크포인트 불일치 {path}: 빠진 키 {missing[:8]} / 버퍼가 아닌 남는 키 {bad[:8]}")
    for k in unexpected:   # 비영속 버퍼 값도 체크포인트 값과 같아야 한다(같은 config 로 다시 계산되는 상수)
        if not torch.allclose(dict(model.named_buffers())[k].float().cpu(), sd[k].float(), atol=1e-6):
            raise RuntimeError(f"비영속 버퍼 {k} 값이 체크포인트와 다르다")
    return ck


class EgoTokens(nn.Module):
    """자차 상태(10) + 명령(3) → (B, n, C). 생성기의 K/V 로 쓴다(언어 자리와 같은 차원)."""

    def __init__(self, in_dim=13, n=8, C=256):
        super().__init__()
        self.n, self.C = n, C
        self.mlp = nn.Sequential(nn.Linear(in_dim, C), nn.GELU(), nn.Linear(C, n * C))
        self.norm = nn.LayerNorm(C)

    def forward(self, x):
        return self.norm(self.mlp(x).view(x.shape[0], self.n, self.C))


def pipeline_with_targets(cfg, target_root):
    pipe = [dict(p) for p in cfg.data.test.pipeline]
    i = [k for k, p in enumerate(pipe) if p["type"] == "NuScenesSparse4DAdaptor"][0]
    pipe.insert(i, dict(type="LoadPseudoSensorBEVTargets", root=target_root, bev_range=[-51.2, -51.2, 51.2, 51.2],
                        grid=[48, 48], obj_z_min=-1.4))
    keys = list(pipe[-1]["keys"])
    for k in ("ego_status", "gt_ego_fut_cmd", "pseudo_sensor_target"):
        if k not in keys:
            keys.append(k)
    pipe[-1] = dict(pipe[-1], keys=keys)
    return pipe


def camera_feat(model, feature_maps):
    if model.use_deformable_func:
        groups = feature_maps_format(feature_maps, inverse=True)
        if len(groups) != 1:
            raise RuntimeError("카메라 해상도가 섞인 입력")
        return groups[0][-1]
    return feature_maps[-1]


@torch.no_grad()
def frozen_inputs(model, data, need_cam):
    """동결 LaQ-AD 에서 언어 K/V (B, L, 256) fp32 · 카메라 FPN 최저 수준 · 자차 입력 (B, 13)."""
    d = dict(data)
    d = model._maybe_load_qwen_cache(d)
    attn = model.head.onedecoder_head.qwen_token_attn
    lang, _ = attn.project_kv(d["qwen_hidden"], d.get("qwen_type"), torch.float32)
    cam = None
    if need_cam:
        cam = camera_feat(model, model.extract_feat(d["img"])).float()
    es = d["ego_status"].float().reshape(lang.shape[0], -1)
    cmd = d["gt_ego_fut_cmd"].float().reshape(lang.shape[0], -1)
    return lang, d["qwen_mask"], cam, torch.cat([es, cmd], 1)


def make_donors(scenes, seed):
    """표본 i → 다른 장면의 기증 표본 donor[i] (고정 난수 순열 + 같은 장면이면 교환). 모든 i 에서 장면이 달라야 한다."""
    n = len(scenes)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    for i in range(n):
        if scenes[perm[i]] != scenes[i]:
            continue
        for j in rng.permutation(n):
            if scenes[perm[j]] != scenes[i] and scenes[perm[i]] != scenes[j]:
                perm[i], perm[j] = perm[j], perm[i]
                break
    bad = [i for i in range(n) if scenes[perm[i]] == scenes[i]]
    if bad:
        raise RuntimeError(f"다른 장면 기증 표본을 정하지 못한 표본 {len(bad)} 개")
    return perm.tolist()


def run_variant(name, gens, ego_mods, lang, lmask, cam, ego, data):
    g = gens[name]
    B = lang.shape[0]
    if name == "language":
        return g(lang, lmask)
    if name == "ego":
        return g(ego_mods(ego), None)
    ct = g.camera_tokens(cam, data["projection_mat"].float(), data["image_wh"].float())
    if name == "language_camera":
        return g(lang, lmask, ct)
    return g(lang.new_zeros(B, 0, lang.shape[-1]), None, ct)   # camera


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py")
    ap.add_argument("--checkpoint", default="results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s0/iter_7032_ema.pth")
    ap.add_argument("--gen-config", default="configs/nuscenes/pseudo_sensor/e3_nuim/stage1/train.py")
    ap.add_argument("--target-root", default="data/nuscenes/pseudo_sensor_bev48")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)   # 수정(2026-11-17, 검토 지적 2): CPU 할당량 포화 → 12 → 6, prefetch 2
    ap.add_argument("--val-max", type=int, default=0, help="0 = val 6,019 전부")
    ap.add_argument("--val-stride", type=int, default=1, help="스모크 전용: val K 개마다 1 개")
    ap.add_argument("--train-max", type=int, default=0, help="스모크 전용: train 앞 N 표본에서만 뽑는다(0 = 28,130 전부)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "pilot_results.json")):   # 수정(2026-11-17, 검토 지적 3): 결과 덮어쓰기 금지
        raise SystemExit(f"{a.out}/pilot_results.json 이 이미 있다 — 다른 --out 을 쓸 것")
    torch.set_num_threads(4)   # 수정(2026-11-17, 검토 지적 2)
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    t_all = time.time()

    cfg = Config.fromfile(a.config)
    gen_cfg = dict(Config.fromfile(a.gen_config).model.pseudo_sensor)
    gen_cfg.pop("type")
    need_cam = any(v in CAM_VARIANTS for v in a.variants)
    pipe = pipeline_with_targets(cfg, a.target_root)
    # 영상 읽기는 늘 한다(NuScenesSparse4DAdaptor 가 img_shape 로 projection_mat·image_wh 를 만든다 — 빼면 KeyError, 스모크 실측).

    def make_ds(split):
        d = cfg.data.test.copy()
        d.ann_file = f"data/infos/nuscenes_infos_{split}.pkl"
        d.pipeline = pipe
        d.test_mode = True
        return build_dataset(d)

    ds_tr, ds_va = make_ds("train"), make_ds("val")
    coll = partial(collate, samples_per_gpu=a.batch)
    if a.train_max > 0:
        ds_tr = torch.utils.data.Subset(ds_tr, list(range(min(a.train_max, len(ds_tr)))))
    sampler = torch.utils.data.RandomSampler(ds_tr, replacement=True, num_samples=a.iters * a.batch,
                                             generator=torch.Generator().manual_seed(a.seed))
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=a.batch, sampler=sampler, num_workers=a.workers,
                                        collate_fn=coll, persistent_workers=False, prefetch_factor=2)
    va_idx = list(range(0, len(ds_va), max(1, a.val_stride)))
    va_idx = va_idx if a.val_max <= 0 else va_idx[:a.val_max]
    dl_va = torch.utils.data.DataLoader(torch.utils.data.Subset(ds_va, va_idx), batch_size=a.batch, shuffle=False,
                                        num_workers=a.workers, collate_fn=coll, prefetch_factor=2)
    # 언어 섞기 기증 표본(다른 장면) — 같은 val 범위 안에서 고정 순열, 언어 캐시만 읽는 로더를 val 로더와 같은 순서로 돈다
    scenes = [ds_va.data_infos[i].get("scene_token") for i in va_idx]
    if any(sc is None for sc in scenes):
        raise RuntimeError("val info 에 scene_token 이 없다")
    donors = [va_idx[j] for j in make_donors(scenes, a.seed)]
    teacher = [p for p in cfg.data.test.pipeline if p["type"] == "LoadTeacherCacheNusc"]
    assert len(teacher) == 1
    dcfg = cfg.data.test.copy()
    dcfg.ann_file = "data/infos/nuscenes_infos_val.pkl"
    dcfg.pipeline = [dict(teacher[0]), dict(type="Collect", keys=["qwen_hidden", "qwen_mask", "qwen_type"],
                                            meta_keys=["token", "scene_token"])]
    dcfg.test_mode = True
    ds_donor = build_dataset(dcfg)
    dl_donor = torch.utils.data.DataLoader(torch.utils.data.Subset(ds_donor, donors), batch_size=a.batch, shuffle=False,
                                           num_workers=max(1, a.workers // 2), collate_fn=coll, prefetch_factor=2)
    print(f"[pilot] 언어 섞기: val {len(va_idx)} 표본 모두 다른 장면 기증 표본(seed {a.seed})", flush=True)

    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    load_checked(model, a.checkpoint)
    if cfg.get("fp16"):
        wrap_fp16_model(model)   # 학습·평가와 같이 영상 백본은 fp16 autocast
    model = model.cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)

    gens, params = {}, []
    for v in a.variants:
        torch.manual_seed(a.seed)
        g = PseudoSensorBEVGenerator(**dict(gen_cfg, use_camera=v in CAM_VARIANTS)).cuda().train()
        gens[v] = g
        params.append(list(g.parameters()))
    ego_mod = EgoTokens().cuda().train() if "ego" in a.variants else None
    if ego_mod is not None:
        params[a.variants.index("ego")] += list(ego_mod.parameters())
    opts = {v: torch.optim.AdamW(ps, lr=a.lr, weight_decay=0.01) for v, ps in zip(a.variants, params)}
    sched = lambda it: min(1.0, (it + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * it / a.iters))  # noqa: E731
    print(f"[pilot] 변형 {a.variants}, iter {a.iters} × batch {a.batch}, 동결 모델 {a.checkpoint}", flush=True)

    log = []
    t0 = time.time()
    for it, batch in enumerate(dl_tr):
        data = scatter(batch, [torch.cuda.current_device()])[0]
        tgt = data["pseudo_sensor_target"]
        lang, lmask, cam, ego = frozen_inputs(model, data, need_cam)
        rec = {"iter": it}
        for v in a.variants:
            for gp in opts[v].param_groups:
                gp["lr"] = a.lr * sched(it)
            out = run_variant(v, gens, ego_mod, lang, lmask, cam, ego, data)
            losses = gens[v].loss(out, tgt)
            tot = sum(losses.values())
            if not torch.isfinite(tot):
                raise FloatingPointError(f"pilot {v} iter {it}: 비유한 손실 {losses}")
            opts[v].zero_grad(set_to_none=True)
            tot.backward()
            torch.nn.utils.clip_grad_norm_([p for gp in opts[v].param_groups for p in gp["params"]], 10.0)
            opts[v].step()
            rec[v] = {k.replace("pseudo_loss_", ""): float(x) for k, x in losses.items()}
        if it % 100 == 0 or it + 1 == a.iters:
            el = time.time() - t0
            print(f"[pilot] iter {it}/{a.iters} {el / (it + 1):.2f} s/iter 남은 {el / (it + 1) * (a.iters - it - 1) / 60:.0f} 분 | "
                  + " | ".join(f"{v} " + " ".join(f"{k} {x:.3f}" for k, x in rec[v].items()) for v in a.variants), flush=True)
            log.append(rec)
    torch.save({v: g.state_dict() for v, g in gens.items()} | ({"ego_tokens": ego_mod.state_dict()} if ego_mod else {}),
               os.path.join(a.out, "generators.pth"))

    # ---- val 평가 ----
    cc = next(iter(gens.values())).cell_centers_metric()
    mets = {v: PseudoSensorMetric(cc) for v in a.variants}
    if "language" in a.variants:
        mets["language_shuffled"] = PseudoSensorMetric(cc)
    prior_p = os.path.join(a.target_root, "prior_train.npz")
    prior = torch.from_numpy(np.load(prior_p)["prior"]).float() if os.path.exists(prior_p) else None
    if prior is not None:
        mets["prior"] = PseudoSensorMetric(cc)
    for g in gens.values():
        g.eval()
    if ego_mod is not None:
        ego_mod.eval()
    t1 = time.time()
    with torch.no_grad():
        n_seen = 0
        for k, (batch, dbatch) in enumerate(zip(dl_va, dl_donor)):
            data = scatter(batch, [torch.cuda.current_device()])[0]
            tgt = data["pseudo_sensor_target"]
            lang, lmask, cam, ego = frozen_inputs(model, data, need_cam)
            for v in a.variants:
                mets[v].update(PseudoSensorBEVGenerator.decode(run_variant(v, gens, ego_mod, lang, lmask, cam, ego, data)), tgt)
            if "language" in a.variants:
                dd = scatter(dbatch, [torch.cuda.current_device()])[0]
                B = lang.shape[0]
                exp_tok = [ds_va.data_infos[i]["token"] for i in donors[n_seen:n_seen + B]]
                if [m["token"] for m in dd["img_metas"]] != exp_tok or any(
                        m["scene_token"] == mm["scene_token"] for m, mm in zip(dd["img_metas"], data["img_metas"])):
                    raise RuntimeError(f"언어 섞기 기증 배치 {k} 가 정해진 기증 표본·다른 장면 조건과 다르다")
                dd = model._maybe_load_qwen_cache(dict(dd))
                dlang, _ = model.head.onedecoder_head.qwen_token_attn.project_kv(dd["qwen_hidden"], dd.get("qwen_type"), torch.float32)
                out = gens["language"](dlang, dd["qwen_mask"])
                mets["language_shuffled"].update(PseudoSensorBEVGenerator.decode(out), tgt)
            if prior is not None:
                mets["prior"].update(prior.to(tgt.device)[None].expand(tgt.shape[0], -1, -1, -1), tgt)
            n_seen += lang.shape[0]
        if n_seen != len(va_idx):
            raise RuntimeError(f"val 평가 표본 {n_seen} != {len(va_idx)}")
        if prior is None:
            raise FileNotFoundError(f"{prior_p} 가 없다 — 사전 분포 기준선은 판정에 필요하다")
        cnt = {k: m.compute()["num_samples"] for k, m in mets.items()}
        if set(cnt.values()) != {len(va_idx)}:
            raise RuntimeError(f"모든 입력이 같은 val 표본을 덮어야 한다: {cnt}")
    res = {name: m.compute() for name, m in mets.items()}
    meta = dict(args=vars(a), train_time_min=(t1 - t0) / 60, eval_time_min=(time.time() - t1) / 60,
                total_time_min=(time.time() - t_all) / 60, train_log=log)
    json.dump(dict(results=res, meta=meta), open(os.path.join(a.out, "pilot_results.json"), "w"), indent=1)
    keys = [k for k in next(iter(res.values())).keys() if k != "num_samples"]
    lines = ["| 입력 | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, r in res.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[k]:.4f}" for k in keys) + " |")
    open(os.path.join(a.out, "pilot_table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"[pilot] 최대 GPU 메모리 할당 {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    print(f"[pilot] 학습 {meta['train_time_min']:.1f} 분, 평가 {meta['eval_time_min']:.1f} 분, 전체 {meta['total_time_min']:.1f} 분", flush=True)


if __name__ == "__main__":
    main()
