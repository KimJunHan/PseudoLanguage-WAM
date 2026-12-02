# 수정(2026-11-26): 사용자 결정 "통합 세계 모델 교사 캐시 → 학생 재학습" — 새 파일(사본).
#   ./train_ddp1.py(= 기준 2단계 + wmv2 교사)의 GPU 3장 판. optimizer step 당 표본·lr·BN 묶음을 기준과 같게:
#     기준  GPU 1 × batch 8 × 누적 6 (스트림 그룹 6) = step 당 독립 시퀀스 48, lr 2e-5(계획·자차 ×10), step 5,860
#     이 판 GPU 3 × batch 8 × 누적 2 (스트림 그룹 2) = 8 × 3 × 2 = 48, 같은 lr, step 5,860
#   iter 기준 값만 ×2/6: 총 35,160 → 11720, warmup 3,000 → 1000, 체크포인트·평가 간격 3,516 → 1172. EMA update_every=2(decay 0.9985·ramp 267 step 그대로).
#   DDP 설정 = 기준 1단계 DDP 와 같은 두 가지: backbone_cp_non_reentrant(수식 동일, mmdet_train.py 주석) · seed_rank_offset.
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
run_name = "hipad_nusc_laq_wmv2_stage2_e3_nuim_ddp3"
