# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습" — 새 파일. ./train_ddp1.py 의 GPU 3 장 판(GPU 3 × batch 8 × 누적 2 = 48, 같은 lr·step 5,860).
#   configs/nuscenes/wmv2/stage2/train_ddp3.py 와 같은 등가 규칙: iter 기준 값 ×2/6, EMA update_every=2(decay·ramp 그대로),
#   DDP 설정 backbone_cp_non_reentrant(수식 같음)·seed_rank_offset.
_base_ = ["./train_ddp1.py"]
cumulative_iters = 2
runner = dict(type="IterBasedRunner", max_iters=35160 * cumulative_iters // 6)   # 11720
checkpoint_config = dict(interval=3516 * cumulative_iters // 6, max_keep_ckpts=3)
evaluation = dict(interval=3516 * cumulative_iters // 6)
optimizer_config = dict(cumulative_iters=cumulative_iters)
lr_config = dict(warmup_iters=3000 * cumulative_iters // 6)
custom_hooks = [dict(type="EMASidecarHook", decay=0.9985, ramp_steps=267, update_every=cumulative_iters,
                     max_keep=3, priority="ABOVE_NORMAL")]
data = dict(num_stream_groups=cumulative_iters)
model = dict(head=dict(onedecoder_head=dict(num_stream_groups=cumulative_iters)))
backbone_cp_non_reentrant = True
seed_rank_offset = True
run_name = "hipad_nusc_dnfinal_lang_stage2_ddp3"
