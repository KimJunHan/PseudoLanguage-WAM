# 수정(2026-11-09): 사용자 결정 "학습 하나 더 올리자"(VRAM 80 %) → GPU0 에서 NAVSIM 1단계 z 속도 수정 레시피 본 학습을 미리 시작.
#   ./train_e3_nuim_ddp2_gtfilt_vz0.py(z(-5,10)·카메라 시야 GT 필터 + VZ 0 고정·vel_dims=2, lr 4e-4)를 GPU 1장 × 배치 32 × 누적 2 로.
#   검증 실행 V7(results/diag_navsim_s1_div_20261109/verify_V7_s0/cfg_V7_s0.py)과 같은 배치·누적·그룹·iter·warmup·EMA·체크포인팅 끔·BN 보정이고,
#   다른 점은 진단 모듈 대신 저장소에 적용된 소스(vz_mode="zero", ObjectHeightRangeFilter·CameraFOVObjectFilter)를 쓰는 것뿐.
#   step 당 표본 64·lr 4e-4·step 43,551 불변. [레시피 변화 — 사용자 승인] BN 배치 통계·손실 양성 수 정규화 단위 16 → 32.
_base_ = ["./train_e3_nuim_ddp2_gtfilt_vz0.py"]

num_gpus, batch_size, cumulative_iters, num_epochs = 1, 32, 2, 27
num_stream_groups = cumulative_iters
navsim_train_scenes = 103288
num_iters_per_epoch = int(navsim_train_scenes // (num_gpus * batch_size * cumulative_iters)) * cumulative_iters   # 3,226

data = dict(samples_per_gpu=batch_size, num_stream_groups=num_stream_groups, workers_per_gpu=8)
optimizer_config = dict(cumulative_iters=cumulative_iters)
lr_config = dict(warmup_iters=500 * cumulative_iters)                    # 1,000 iter = step 500
runner = dict(max_iters=num_iters_per_epoch * num_epochs)                # 87,102 iter = step 43,551
checkpoint_config = dict(interval=num_iters_per_epoch)
evaluation = dict(interval=num_iters_per_epoch,
                  jsonfile_prefix="evaluation/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_gtfilt_vz0_b32_1gpu")
custom_hooks = [dict(type="EMASidecarHook", decay=0.999798, ramp_steps=1984, update_every=cumulative_iters,
                     max_keep=3, priority="ABOVE_NORMAL"),
                dict(type="BackboneBNMomentumCompatHook", base_momentum=0.1, prefix="layer", priority="VERY_HIGH")]
model = dict(img_backbone=dict(with_cp=False), head=dict(onedecoder_head=dict(num_stream_groups=num_stream_groups)))
run_name = "hipad_navsim_laq_v2_teacher_stage1_e3_nuim_gtfilt_vz0_b32_1gpu"
