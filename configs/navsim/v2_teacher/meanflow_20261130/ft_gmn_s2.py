# 신규(2026-11-30): MeanFlow 관문(docs/meanflow_planner_20261130.md §4) — 군 gmn(추가 군 mf_gmn, §8), 시드 2.
#   시작 = 현재 NAVSIM 최종 GRPO 시드 2 EMA, 학습 시드 = 실행 인자 --seed 2. 동결 기준 = 시작 가중치(동결 텐서가 끝까지 비트 동일한지 검사).
#   mmcv config 는 부모 파일의 파이썬 변수를 자식에서 참조할 수 없어 custom_hooks 를 ft_base.py 와 같은 내용으로 다시 적는다(ref_checkpoint 만 채움).
_base_ = ["./ft_gmn_base.py"]
init_ckpt = "./results/grpo_navsim_safe_20261116/runs/full_s2/final_ema.pth"
load_from = init_ckpt
custom_hooks = [
    dict(type="FreezeParamsHook",
         trainable_regex=[r"^head\.onedecoder_head\.(plan_|ego_|motion_)", r"^head\.onedecoder_head\.layers\.\d+\.(plan|ego)\.",
                          r"^head\.onedecoder_head\.qwen_token_attn\.gate_sep$"],
         trainable_ops=dict(inter_gnn=None, temp_gnn=[2]),
         ref_checkpoint=init_ckpt,
         expect_frozen_prefixes=["img_backbone.", "img_neck.", "depth_branch.", "head.onedecoder_head.det_", "head.onedecoder_head.map_"],
         expect_trainable_prefixes=["head.onedecoder_head.plan_refine.", "head.onedecoder_head.ego_refine.",
                                    "head.onedecoder_head.motion_refine.", "head.onedecoder_head.qwen_token_attn.gate_sep"],
         frozen_alias_prefixes=["head.onedecoder_head.ego_anchor_encoder."],
         priority="VERY_HIGH"),
    dict(type="EMASidecarHook", decay=0.997959, ramp_steps=196, update_every=6, max_keep=1, priority="ABOVE_NORMAL"),
]
run_name = "hipad_navsim_meanflow_20261130_gmn_s2"
