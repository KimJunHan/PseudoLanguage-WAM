# 수정(2026-11-10): 사용자 결정 "인지 고정" — MCMC SFT(../mcmc_sft/sft_mcmc.py) 를 인지 고정 2단계 위에서, 같은 인지 고정으로.
#   ../mcmc_sft/sft_mcmc.py 와 모델·데이터·손실·lr 2e-6 고정·7,032 micro-iter(2 에폭)·EMA(0.99251, ramp 53)·배치가 같고 아래만 다르다.
#   (1) load_from = 인지 고정 2단계 EMA(iter_35160_ema.pth).
#   (2) 정답 = 같은 생성기·같은 인자(v2.3: eps 0.5, 10 단계, 시드 20261105, 부드러운 제안 ℓ=1 s, 속도 구간 0.5/3/6/9, 후진 금지 0.05 m)로
#       인지 고정 2단계 EMA 의 train 덤프에서 다시 만든 파일(원 체인과 같은 절차 — 정답은 기반 모델 계획 모드에 의존).
#   (3) FreezeParamsHook — 2단계와 같은 동결 집합, 기준 = 1단계 EMA(2단계 EMA 의 동결 값과 비트 동일해야 함 → 최종 인지 = 1단계).
#   동결 정규식·훅 설정은 ../train_e3_nuim_frozen_percep.py 와 글자 그대로 같다(상속 config 는 다른 base 의 변수를 읽을 수 없어 다시 적음;
#   같음은 tools/check_frozen_ckpt.py cfg-pair 로 검사 — 체인 시작 전 실행).
_base_ = ["../mcmc_sft/sft_mcmc.py"]

cumulative_iters = 6  # base 와 같은 값(재기재)
stage1_ckpt = "./results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth"

FROZEN_PERCEP_TRAINABLE = [
    r"^head\.onedecoder_head\.(plan_|ego_|motion_)",
    r"^head\.onedecoder_head\.layers\.\d+\.(plan|ego)\.",
# 수정(2026-11-10): 사용자 결정 "공유 언어 경로도 고정" — qwen_token_proj·token_type_embed·attn 은 det/map 행도 쓰므로 동결(인지 출력 = 1단계 비트 동일), 계획 게이트 gate_sep 만 학습.
    r"^head\.onedecoder_head\.qwen_token_attn\.gate_sep$",  # 이전: (qwen_token_proj\.|token_type_embed$|attn\.|gate_sep$)
]
FROZEN_PERCEP_TRAINABLE_OPS = dict(inter_gnn=None, temp_gnn=[2])

freeze_hook = dict(
    type="FreezeParamsHook",
    trainable_regex=FROZEN_PERCEP_TRAINABLE,
    trainable_ops=FROZEN_PERCEP_TRAINABLE_OPS,
    ref_checkpoint=stage1_ckpt,
    expect_frozen_prefixes=["img_backbone.", "img_neck.", "depth_branch.", "head.onedecoder_head.det_",
                            "head.onedecoder_head.map_", "head.onedecoder_head.fc_before", "head.onedecoder_head.fc_after"],
    expect_trainable_prefixes=["head.onedecoder_head.plan_refine.", "head.onedecoder_head.ego_refine.",
                               "head.onedecoder_head.motion_refine.",
                               "head.onedecoder_head.qwen_token_attn.gate_sep"],
    frozen_alias_prefixes=["head.onedecoder_head.ego_anchor_encoder."],  # = det_anchor_encoder 같은 객체(unified_decoder.py:279) → 함께 동결
    priority="VERY_HIGH",
)

# ../mcmc_sft/sft_base.py 의 EMA 설정 그대로 + 동결 훅
custom_hooks = [freeze_hook,
                dict(type="EMASidecarHook", decay=0.99251, ramp_steps=53, update_every=cumulative_iters,
                     max_keep=3, priority="ABOVE_NORMAL")]

load_from = "./results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_frozenpercep/iter_35160_ema.pth"
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/nuim_e3_ema_frozenpercep_v23/targets_mcmc.npz"))

run_name = "hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_frozenpercep"
