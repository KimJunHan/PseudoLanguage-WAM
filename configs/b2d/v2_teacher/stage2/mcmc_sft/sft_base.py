# 수정(2026-11-12): B2D MCMC SFT 준비(기동 전, 독립 검토 2회 전 실행 금지) — 새 파일. 3단계 계획 SFT 공통 config = 군 "기반 이어 학습(base)":
#   정답 변경 없음(GT). ../train_e3_nuim.py(B2D 2단계: E3·FPN bf16·E2, 1 GPU 8 × 누적 4, lr 2e-4 cosine, wd 0.01)를 상속하고 아래만 바꾼다.
#   nuScenes configs/nuscenes/v2_teacher/stage2/mcmc_sft/sft_base.py·NAVSIM .../mcmc_sft_vz0_b32/sft_base.py 와 같은 규칙.
#   (1) load_from = B2D 2단계 EMA 변환본 results/hipad_b2d_laq_v2_teacher_stage2_e3_nuim/iter_176064_ema.pth
#       (학생 체인 scripts/b2d/run_v2_teacher_e3_nuim_20261106.sh 의 eval_both → ema_convert 산출 이름; 아직 없음). optimizer 상태는 새로.
#   (2) 길이 = 2단계 optimizer step 의 20 %(nuScenes 10 에폭 → 2 에폭, NAVSIM 10 → 2 와 같은 비율): 44,016 × 0.2 = 8,803 step
#       = 35,212 micro-iter(누적 4). B2D 2단계가 6 에폭이라 에폭 단위(1.2 에폭)로는 떨어지지 않아 step 수로 맞춘다.
#   (3) lr 고정(warmup 없음) = 2단계 정점 lr 2e-4 의 1/10 = 2e-5(nuScenes·NAVSIM 과 같은 1/10 규칙). 배수(img_backbone ×0.5)는 상속.
#   (4) EMA 같은 규칙(창 = 전체 step 의 11.39 %, ramp 4.556 %): 창 1,003 → decay 1 − 1/1,003 = 0.999003, ramp 401, update_every 4.
#   (5) 저장 간격 8,800 micro-iter(= step 2,200, step 경계라 재개 안전) + 마지막(35,212)은 CheckpointHook save_last 기본값으로 저장.
#   (6) 데이터 worker 12 — 2026-11-12 1단계 실측(docs/b2d_s1_workers12_20261112.diff): worker 6 이면 데이터 대기가 병목. 표본 순서·배치·lr 불변.
#   검사 tools/mcmc_sft/check_sft_configs_b2d.py configs.  체인 scripts/b2d/mcmc_sft_b2d_20261112.sh.
_base_ = ["../train_e3_nuim.py"]

cumulative_iters = 4
num_iters_per_epoch = 29344   # = ../train_e3_nuim.py 값(234,769 // 32 × 4)
sft_steps = 8803              # = round(0.2 × 44,016) 내림
max_iters = sft_steps * cumulative_iters   # 35,212

load_from = "./results/hipad_b2d_laq_v2_teacher_stage2_e3_nuim/iter_176064_ema.pth"

sft_lr = 2e-5
optimizer = dict(lr=sft_lr)
lr_config = dict(_delete_=True, policy="Fixed")
runner = dict(type="IterBasedRunner", max_iters=max_iters)
checkpoint_config = dict(interval=8800, max_keep_ckpts=3)
custom_hooks = [dict(type="EMASidecarHook", decay=0.999003, ramp_steps=401, update_every=cumulative_iters,
                     max_keep=3, priority="ABOVE_NORMAL")]
evaluation = dict(interval=max_iters * 10, jsonfile_prefix="evaluation/hipad_b2d_laq_v2_teacher_stage3_sft_base")   # 학습 중 평가 없음
data = dict(workers_per_gpu=12)
run_name = "hipad_b2d_laq_v2_teacher_stage3_sft_base"
