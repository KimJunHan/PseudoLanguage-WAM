# 신규(2026-12-01): GGS-N(nuScenes) config 생성기 — 설계 docs/ggs_planner_design_20261201.md §4.2, 준비 docs/ggs_nusc_b2d_prep_20261201.md §3.
#   NAVSIM 생성기(tools/navsim/ggs/make_cfgs.py, 읽기만)와 같은 방식: 기준 config 를 mmcv 로 읽어 바꿀 곳만 고친 뒤 펼친 .py 로 쓴다.
#   기준(읽기만, 무수정):
#     학습 = configs/nuscenes/v2_teacher/stage2/mcmc_sft/sft_mcmc.py(nuScenes '이전 언어 최종' 3 단계 MCMC SFT: 모델·SFT 정답·배치 8 × 누적 6·lr 2e-6)
#     평가 = configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py(같은 최종 모델의 배포 평가 config)
#   군(4): none = MeanFlow 머리만(SparseOneDecoderMeanFlow + PlanMeanFlowHead — NAVSIM mf 군과 같은 인자, ego_fut_ts 6),
#          G = 교사 Gaussian real, Gshuf = 공여(겹 안 장면 단위 Sattolo) 교사 기하·슬롯, Goff = 교사 Gaussian 없음(로더는 real, 머리가 무효로 둠).
#          GGS 군은 SparseOneDecoderMeanFlowGGSNusc + PlanMeanFlowHeadGGSNusc(models/decoder/noise_t/ggs_nusc.py — 라이다 → GGS 프레임).
#   레시피(NAVSIM GGS-G1 §4.1 과 같은 '미세조정 레시피'를 nuScenes 로):
#     시작 = results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s{s}/iter_7032_ema.pth(시드별 최종 EMA), 학습 시드 = 실행 인자 --seed s.
#     인지 고정 = configs/nuscenes/v2_teacher/stage2/train_e3_nuim_frozen_percep.py 의 FreezeParamsHook 과 같은 학습 집합(ref = 시작 가중치).
#     길이 = ITERS(기본 6,456 micro-iter = 1,076 optimizer step — NAVSIM GGS-G1·G1 과 같은 step 수; 겹 A 14,062 표본의 ≈ 3.7 에폭) — 사용자 확인 필요.
#     EMA = NAVSIM 미세조정과 같은 값·비율(6,456 iter = 1,076 step 에 창 490 step·ramp 196) → 기본 0.997959 / 196 / 6.
#     lr 배수 = 기준 그대로 + plan_meanflow ×100(NAVSIM mf 와 같음).
#     자료 = 학습 ann_file 겹 A(results/ggs_nusc_20261201/infos/nuscenes_infos_ggsA_train.pkl), 평가 ann_file 겹 B(..._ggsB_train.pkl) —
#     평가 config 가 val 을 가리키지 않게 test·val ann_file 모두 겹 B 로 바꾼다(val 사용 금지 규칙의 안전장치).
#   사용: PYTHONPATH=. python tools/nuscenes/ggs/make_cfgs_nusc.py [--iters 6456]
import argparse
import json
import math
import os

from mmcv import Config

TRAIN_SRC = "configs/nuscenes/v2_teacher/stage2/mcmc_sft/sft_mcmc.py"
TEST_SRC = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"
FROZEN_SRC = "configs/nuscenes/v2_teacher/stage2/train_e3_nuim_frozen_percep.py"
DST = "configs/nuscenes/v2_teacher/ggs_20261201"
O = "results/ggs_nusc_20261201"
CALIB_F = f"{O}/calib_teacher_geom_nusc.json"
GEOM = f"{O}/teacher_geom_nusc_train.npz"
DONOR = f"{O}/donor_map_nusc_train.json"
ANN_A = f"{O}/infos/nuscenes_infos_ggsA_train.pkl"
ANN_B = f"{O}/infos/nuscenes_infos_ggsB_train.pkl"
SFT_A = f"{O}/targets_mcmc_ggsA.npz"   # 겹 A 행만 고른 SFT 정답(tools/nuscenes/ggs/subset_sft_targets_nusc.py, 값 동일)
INIT = "./results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s{s}/iter_7032_ema.pth"
ARMS = dict(none=None, G="real", Gshuf="donor", Goff="off")
IMPORTS_MF = ["tools.plan_meanflow_register"]
IMPORTS_GGS = ["tools.ggs_teacher_register", "tools.ggs_decoder_register", "tools.ggs_nusc_register"]
# NAVSIM mf 군(configs/navsim/v2_teacher/meanflow_20261130/ft_mf_base.py)과 같은 머리 인자, ego_fut_ts 만 nuScenes 6
MF_HEAD = dict(type="PlanMeanFlowHead", embed_dims=256, ego_fut_ts=6, hidden_dims=256, num_blocks=3, time_scale=1.0, prior_t=None,
               n_draws=4, t_mu=-0.4, t_sigma=1.0, ratio_r_neq_t=0.25, adaptive_p=1.0, adaptive_c=1e-3, loss_weight=1.0,
               infer_steps=1, prior_seed=1000, replace_output=True, cond_on_pred=True)
# NAVSIM GGS 군(tools/navsim/ggs/make_cfgs.py GGS_HEAD)과 같은 값, ego_fwd 만 0(nuScenes 평가기 자차 상자 중심 = 궤적점)
GGS_HEAD = dict(ggs_enable=True, feat_dims=64, teacher_dims=256, img_dims=256, use_teacher_tok=True, use_img=True,
                rec_weight=0.1, rec_stride=16, ego_fwd=0.0)
SLOT_FOLDERS = ["detection", "map"]
HEAD = ("# 신규(2026-12-01): 생성 파일 — tools/nuscenes/ggs/make_cfgs_nusc.py 산출(손으로 고치지 말 것). GGS-N 관문, 설계 docs/ggs_planner_design_20261201.md §4.2,\n"
        "#   준비 docs/ggs_nusc_b2d_prep_20261201.md. 기준 = nuScenes 이전 언어 최종(mcmc_sft/sft_mcmc.py, test_e3_nuim.py). 검사 tools/verify_ggs_nusc/check_cfgs_ggs_nusc_cpu.py.\n")


def ema_rule(iters, accum=6):
    """NAVSIM 미세조정(mf·GGS-G1: 6,456 iter = 1,076 step 에 0.997959 = 창 490 step, ramp 196)과 같은 상대 비율."""
    steps = iters / accum
    win = 490.0 * steps / 1076.0
    return round(1.0 - 1.0 / win, 6), int(round(196.0 * steps / 1076.0))


def _prepend(p):
    body = open(p).read()
    with open(p, "w") as f:
        f.write(HEAD + body)


def _patch_pipeline(pl, src):
    i = [k for k, p in enumerate(pl) if p["type"] == "LoadTeacherCacheNusc"]
    assert len(i) == 1, i
    ins = [dict(type="LoadTeacherGeomNavsim", geom_file=GEOM, source="donor" if src == "donor" else "real",
                donor_map=DONOR if src == "donor" else None)]
    if src == "donor":
        base = dict(pl[i[0]])
        me = {f: v for f, v in dict(base.get("meta_expect") or {}).items() if f in SLOT_FOLDERS}
        ins.append(dict(type="LoadTeacherDonorSlotsNavsim", map_file=DONOR, folders=list(SLOT_FOLDERS), cache_root=base["cache_root"],
                        hidden_dim=base.get("hidden_dim", 1536), expect_lens=None, meta_expect=me))
    for j, d in enumerate(ins):
        pl.insert(i[0] + 1 + j, d)
    col = [p for p in pl if p["type"] == "Collect"]
    assert len(col) == 1
    keys = ["teacher_geom_obj", "teacher_geom_map"] + (["qwen_hidden_ggs", "qwen_mask_ggs", "qwen_type_ggs"] if src == "donor" else [])
    mkeys = ["teacher_geom_src"] + (["teacher_slots_src"] if src == "donor" else [])
    col[0]["keys"] = list(col[0]["keys"]) + keys
    col[0]["meta_keys"] = list(col[0]["meta_keys"]) + [k for k in mkeys if k not in col[0]["meta_keys"]]
    assert "token" in col[0]["meta_keys"], "GGS 출처 검사는 img_metas token 이 필요"


def patch(cfg, arm, calib):
    src = ARMS[arm]
    ci = cfg.custom_imports
    cfg.custom_imports = dict(imports=list(ci["imports"]) + IMPORTS_MF + (IMPORTS_GGS if src else []), allow_failed_imports=False)
    od = cfg.model.head.onedecoder_head
    assert od.type == "SparseOneDecoder", od.type
    assert od.plan_diffusion is not None and [tuple(t) for t in od.plan_decoder.anchor_types] == [("temp", "2hz")]
    pm = dict(MF_HEAD)
    if src is None:
        od.type = "SparseOneDecoderMeanFlow"
    else:
        od.type = "SparseOneDecoderMeanFlowGGSNusc"
        pm.update(type="PlanMeanFlowHeadGGSNusc", teacher_source=src, calib=calib,
                  norm_scale=tuple(float(x) for x in od.plan_diffusion.norm_scale),
                  norm_offset=tuple(float(x) for x in od.plan_diffusion.norm_offset), **GGS_HEAD)
    od.plan_meanflow = pm
    n = 0
    for split in ("train", "val", "test"):
        if src and split in cfg.data and "pipeline" in cfg.data[split] and any(p["type"] == "LoadTeacherCacheNusc" for p in cfg.data[split].pipeline):
            _patch_pipeline(cfg.data[split].pipeline, src); n += 1
    assert src is None or n >= 1
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=6456)
    a = ap.parse_args()
    calib = json.load(open(CALIB_F))["calib"]
    fz = Config.fromfile(FROZEN_SRC)
    freeze = [h for h in fz.custom_hooks if h["type"] == "FreezeParamsHook"]
    assert len(freeze) == 1
    decay, ramp = ema_rule(a.iters)
    os.makedirs(DST, exist_ok=True)
    out = []
    for arm in ARMS:
        for s in (0, 1, 2):
            c = patch(Config.fromfile(TRAIN_SRC), arm, calib)
            init = INIT.format(s=s)
            c.load_from = init
            c.init_ckpt = init
            c.data.train.ann_file = ANN_A
            assert c.data.train.plan_sft_target_file == "results/mcmc_sft/nuim_e3_ema_v23/targets_mcmc.npz"
            c.data.train.plan_sft_target_file = SFT_A
            for sp in ("val", "test"):
                if sp in c.data:
                    c.data[sp].ann_file = ANN_B
            c.runner = dict(type="IterBasedRunner", max_iters=a.iters)
            c.checkpoint_config = dict(interval=a.iters, max_keep_ckpts=1)
            c.evaluation = dict(interval=10 ** 9)
            fh = dict(freeze[0]); fh["ref_checkpoint"] = init
            c.custom_hooks = [fh, dict(type="EMASidecarHook", decay=decay, ramp_steps=ramp, update_every=6, max_keep=1, priority="ABOVE_NORMAL")]
            ck = dict(c.optimizer.paramwise_cfg.custom_keys)
            ck["plan_meanflow"] = dict(lr_mult=100.0)
            c.optimizer.paramwise_cfg.custom_keys = ck
            c.run_name = f"hipad_nusc_ggs_20261201_{arm}_s{s}"
            p = f"{DST}/ft_{arm}_s{s}.py"; c.dump(p); _prepend(p); out.append(p)
        c = patch(Config.fromfile(TEST_SRC), arm, calib)
        for sp in ("val", "test"):
            if sp in c.data:
                c.data[sp].ann_file = ANN_B
        c.data.train.ann_file = ANN_A
        c.evaluation = dict(c.get("evaluation", {}), jsonfile_prefix=f"evaluation/hipad_nusc_ggs_20261201_test_{arm}")
        c.run_name = f"hipad_nusc_ggs_20261201_test_{arm}"
        p = f"{DST}/test_{arm}.py"; c.dump(p); _prepend(p); out.append(p)
    print("ok", len(out), sorted(os.path.basename(x) for x in out), f"iters {a.iters}, EMA {decay}/{ramp}/6")


if __name__ == "__main__":
    main()
