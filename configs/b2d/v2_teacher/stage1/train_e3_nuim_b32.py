# 수정(2026-11-09): VRAM→속도(docs/vram_speed_nocp_20261109.md, 사용자 결정 "GPU 당 배치 키우고 누적 줄이기 승인") — B2D 1단계 1 GPU 레시피
#   ./train_e3_nuim.py(1 GPU × 16 × 누적 4, lr 2e-4, 176,064 micro-iter = step 44,016)의 배치 32 변형.
#   (1) 백본 체크포인팅 끔 + BackboneBNMomentumCompatHook(블록 BN momentum 0.1 → 0.19 = with_cp 재계산 2 회 갱신과 같은 수식).
#   (2) 1 GPU × 배치 32 × 누적 2(스트림 그룹 2): step 당 표본·독립 시퀀스 64, lr 그대로. [레시피 변화 — 사용자 승인] BN 배치 통계 표본 16 → 32.
#   (3) iter 기준 값 = step × 2: 에폭 14,672 → 7,336 iter, 총 176,064 → 88,032(step 44,016 불변), warmup 2,000 → 1,000(= step 500),
#       체크포인트·평가 매 에폭, EMA update_every 4 → 2(decay 0.999801·ramp 2,005 는 step 기준 불변).
#   workers_per_gpu 는 ./train.py 의 6(RAM 지시) 그대로 — 배치 32 측정 data_time 은 문서 참고.
_base_ = ["./train_e3_nuim.py"]

num_gpus, batch_size, cumulative_iters, num_epochs = 1, 32, 2, 12
num_stream_groups = cumulative_iters
b2d_train_frames = 234769
num_iters_per_epoch = int(b2d_train_frames // (num_gpus * batch_size * cumulative_iters)) * cumulative_iters   # 7,336

data = dict(samples_per_gpu=batch_size, num_stream_groups=num_stream_groups)
optimizer_config = dict(cumulative_iters=cumulative_iters)
lr_config = dict(warmup_iters=500 * cumulative_iters)                    # 1,000 iter = step 500
runner = dict(max_iters=num_iters_per_epoch * num_epochs)                # 88,032 = step 44,016
checkpoint_config = dict(interval=num_iters_per_epoch)
evaluation = dict(interval=num_iters_per_epoch)
custom_hooks = [dict(type="EMASidecarHook", decay=0.999801, ramp_steps=2005, update_every=cumulative_iters,
                     max_keep=3, priority="ABOVE_NORMAL"),
                dict(type="BackboneBNMomentumCompatHook", base_momentum=0.1, prefix="layer", priority="VERY_HIGH")]
model = dict(img_backbone=dict(with_cp=False), head=dict(onedecoder_head=dict(num_stream_groups=num_stream_groups)))
run_name = "hipad_b2d_laq_v2_teacher_stage1_e3_nuim_b32"
