# 신규(2026-11-30): 사용자 요청 "mean flow diffusion 개념 도입" — MeanFlow 관문(docs/meanflow_planner_20261130.md §4)의 공통 미세조정 설정.
#   기반 = MCMC SFT 설정(../stage2/mcmc_sft_vz0_b32/sft_mcmc.py: 모델 구조·SFT 정답·데이터·배치 8 × 누적 6·lr 2e-6 Fixed·EMA 같음 —
#   GRPO 학습의 --model-config 와 같은 파일). 바뀌는 것:
#   (1) 시작 가중치 = 현재 NAVSIM 최종 GRPO 시드 s 의 EMA(results/grpo_navsim_safe_20261116/runs/full_s{s}/final_ema.pth) — 시드별 파일에서 지정.
#   (2) 인지 고정(FreezeParamsHook, nuScenes ../../../nuscenes/v2_teacher/stage2/train_e3_nuim_frozen_percep.py 와 같은 학습 집합):
#       학습 = plan_*/ego_*/motion_* 모듈(plan_meanflow 포함) · layers.N.plan/.ego · inter_gnn · temp_gnn attns.2 · qwen gate_sep. 나머지 동결.
#       두 군(대조 ctrl·MeanFlow mf)이 같은 동결 집합을 쓴다(mf 는 plan_meanflow 머리만 더 있음).
#   (3) 길이 = 6,456 micro-iter(= 1,076 optimizer step, navtrain 103,288 장면의 0.5 에폭). 두 군 같음.
#   (4) custom_imports 에 MeanFlow 등록 모듈 추가(대조군에서는 쓰이지 않음 — 등록만).
_base_ = ["../stage2/mcmc_sft_vz0_b32/sft_mcmc.py"]
custom_imports = dict(imports=["tools.navsim_v2_teacher_register", "tools.plan_diffusion_map_register", "tools.plan_meanflow_register"],
                      allow_failed_imports=False)
cumulative_iters = 6
mf_gate_iters = 6456
runner = dict(type="IterBasedRunner", max_iters=mf_gate_iters)
checkpoint_config = dict(interval=mf_gate_iters, max_keep_ckpts=1)
evaluation = dict(interval=10 ** 9)  # 관문은 덤프·채점으로 평가(--no-validate)

MF_TRAINABLE = [
    r"^head\.onedecoder_head\.(plan_|ego_|motion_)",
    r"^head\.onedecoder_head\.layers\.\d+\.(plan|ego)\.",
    r"^head\.onedecoder_head\.qwen_token_attn\.gate_sep$",
]
MF_TRAINABLE_OPS = dict(inter_gnn=None, temp_gnn=[2])
init_ckpt = None  # 시드별 파일에서 지정
freeze_hook = dict(
    type="FreezeParamsHook",
    trainable_regex=MF_TRAINABLE,
    trainable_ops=MF_TRAINABLE_OPS,
    ref_checkpoint=None,  # 시드별 파일에서 init_ckpt 로
    expect_frozen_prefixes=["img_backbone.", "img_neck.", "depth_branch.", "head.onedecoder_head.det_",
                            "head.onedecoder_head.map_"],
    expect_trainable_prefixes=["head.onedecoder_head.plan_refine.", "head.onedecoder_head.ego_refine.",
                               "head.onedecoder_head.motion_refine.", "head.onedecoder_head.qwen_token_attn.gate_sep"],
    frozen_alias_prefixes=["head.onedecoder_head.ego_anchor_encoder."],
    priority="VERY_HIGH",
)
ema_hook = dict(type="EMASidecarHook", decay=0.997959, ramp_steps=196, update_every=cumulative_iters, max_keep=1, priority="ABOVE_NORMAL")
custom_hooks = [freeze_hook, ema_hook]  # 시드별 파일이 ref_checkpoint 를 채워 다시 적는다
