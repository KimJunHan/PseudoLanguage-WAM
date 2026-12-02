#!/bin/bash
# 수정(2026-11-11): NAVSIM 2단계 체인 — 1단계 vz0_b32 본 학습(GPU1+3 DDP2, scripts/navsim/run_s1_vz0_b32_ddp2_g13_20261110.sh MODE=main)이
#   끝나면 이어서 2단계 학습(GPU3 1장, 레시피 불변 8 × 누적 6, 129,060 iter) → 1단계·2단계 navtest 추론(원·EMA) → 2단계 EPDMS 를 돈다.
#   run_v2_teacher_e3_nuim_gtfilt_vz0_20261109.sh 를 복사해 아래만 바꿨다(나머지 대기·검사·추론 코드는 그대로):
#   (a) 1단계 학습 단계 없음. 대신 s1_done 대기 = 1단계 실행 스크립트(PID 파일 없이 프로세스 이름으로 확인)가 끝났고,
#       launcher.log 마지막 줄이 "train 프로세스 종료 rc=0" 이고, iter_43551.pth·ema_iter_43551.pth 가 있음. rc≠0 이면 정지.
#   (b) 이름: S1/S1_CFG/T1_CFG = 1단계 _b32 짝, S2_CFG/T2_CFG = 2단계 _b32 짝(load_from = 1단계 iter_43551_ema.pth),
#       S2 = ..._stage2_e3_nuim_gtfilt_vz0_b32, 표식 .chain_navsim_v2_e3_nuim_gtfilt_vz0_b32, 잠금 results/.${S2}_chain.lock.
#   (c) M1 = 43,551(DDP2 배치 32 × 누적 1 config), jsonfile_prefix 는 …_gtfilt_vz0_b32 이어야 한다.
#   (d) results/$S1 은 1단계 실행 스크립트가 만든 폴더라 소유 표식 검사·claim_dir 대상에서 뺀다(EMA 변환본 iter_43551_ema.pth 만 그 폴더에 추가).
#   (e) 2단계는 GPU3 만 쓰므로 GPU1·nuScenes MCMC 체인 대기(gpu1_mcmc_free_twice)는 하지 않는다. MAX_RETRY=3(common.sh 기본 20 대신).
#   사용: setsid nohup bash scripts/navsim/run_s2_vz0_b32_after_s1_g3_20261111.sh > results/chain_navsim_s2_vz0_b32_g3_20261111.log 2>&1 < /dev/null &
#   (CHAIN_DRYRUN=1 이면 정적 검사·대기 조건 1회 확인 후 종료)
# ---- 이하 원본(run_v2_teacher_e3_nuim_gtfilt_vz0_20261109.sh) 머리 주석 ----
# 수정(2026-11-09): NAVSIM 1단계 VZ 제거(vz0) 체인 — run_v2_teacher_e3_nuim_gtfilt_20261109.sh(무수정) 복사본.
#   근거: docs/navsim_s1_divergence_20261109.md §11, docs/navsim_s1_vz_fix_20261109.md. 바뀐 것만:
#   (a) config 4개 = stage1/train_e3_nuim_ddp2_gtfilt_vz0.py, stage2/train_e3_nuim_gtfilt_vz0.py,
#       stage1/test_e3_nuim_gtfilt_vz0.py, stage2/test_e3_nuim_gtfilt_vz0.py(모두 vz_mode="zero", vel_dims=2).
#   (b) 폴더·표식·잠금·포트 새 이름: S1/S2 에 _vz0, OWN_MARK .chain_navsim_v2_e3_nuim_gtfilt_vz0, port 29687.
#   (c) 정적 검사 추가: 4개 config 의 vz_mode/vel_dims, 2단계 전·각 추론 전 엄격 적재(tools/navsim/grpo/check_load.py, CPU).
#   (d) gtfilt 체인과 같은 GPU1+3 을 쓰므로 gtfilt 체인이 돌고 있으면 기다린다(OLD_CHAIN_RE 에 gtfilt 체인도 포함).
#   사용: setsid nohup bash scripts/navsim/run_v2_teacher_e3_nuim_gtfilt_vz0_20261109.sh > results/cloud_gpu13_navsim_v2_teacher_e3_nuim_gtfilt_vz0.log 2>&1 < /dev/null &
#   ⚠ 실질 학습 기동은 사용자 승인 사항(독립 검토 2회 뒤).
# 수정(2026-11-09): NAVSIM 1단계 발산 대응 — scripts/navsim/run_v2_teacher_e3_nuim_20261105.sh(무수정)를 복사한 GT 필터 체인.
#   근거·정의: docs/navsim_s1_divergence_20261109.md §7(V4), docs/navsim_gt_filter_20261109.md. 바뀐 것만:
#   (a) 1단계 config = configs/navsim/v2_teacher/stage1/train_e3_nuim_ddp2_gtfilt.py, S1 = ..._stage1_e3_nuim_ddp2_gtfilt(새 폴더, 처음부터 학습).
#       옛 발산 런 폴더 results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2(latest.pth → iter_3226, 표식 .chain_navsim_v2_e3_nuim)는
#       읽지도 재개하지도 않는다. 이 체인의 폴더 표식도 새 이름(.chain_navsim_v2_e3_nuim_gtfilt)이라 옛 폴더를 자기 것으로 보지 않는다.
#       시작 즉시 results/$S1 에 latest.pth 가 있으면 그 링크 대상이 results/$S1 안의 파일인지 확인한다(밖을 가리키면 정지).
#   (b) 2단계 config = configs/navsim/v2_teacher/stage2/train_e3_nuim_gtfilt.py, S2 = ..._stage2_e3_nuim_gtfilt
#       (load_from = results/$S1/iter_87102_ema.pth — 아래 :251 근처 대조 검사 그대로). 잠금 = results/.${S2}_chain.lock(새 이름).
#   (c) 대기: 옛 NAVSIM 체인(run_v2_teacher_e3_nuim_20261105.sh)이 돌고 있으면 기다린다(같은 GPU1+3·같은 포트 29681 충돌 방지 —
#       옛 체인을 다시 띄우면 옛 폴더 iter_3226 에서 옛 레시피로 재개하므로 띄우지 말 것). mcmc_idle 은 nuScenes MCMC 체인만 본다:
#       NAVSIM MCMC 체인(run_mcmc_sft_navsim.sh, GPU3 전용, 2단계 EMA 를 기다림)은 GPU1 을 쓰지 않으므로 1단계를 막지 않는다
#       (#이전 '^bash [^ ]*run_mcmc_sft_' 전부 — NAVSIM MCMC 체인을 미리 띄우면 1단계 torchrun 이 영영 대기).
#   (d) 추론 config 는 종전 그대로(stage{1,2}/test_e3_nuim.py — test 파이프라인·모델 같음, 평가 GT 불변).
#   사용: setsid nohup bash scripts/navsim/run_v2_teacher_e3_nuim_gtfilt_20261109.sh > results/cloud_gpu13_navsim_v2_teacher_e3_nuim_gtfilt.log 2>&1 < /dev/null &
#   ⚠ 실질 학습 기동은 사용자 승인 사항(독립 검토 2회 뒤). 이하 원 스크립트 머리 주석(기록용).
# 수정(2026-11-06): 사용자 결정 — NAVSIM 학생 체인 재구성(미기동 상태에서 수정).
#   (1) 1단계 = 처음부터 GPU1+GPU3 DDP2(torchrun 2, configs/navsim/v2_teacher/stage1/train_e3_nuim_ddp2.py, 2 × 16 × 누적 2,
#       87,102 micro-iter = step 43,551 — 1 GPU config 와 같은 step 일정) → results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2.
#       1 GPU → DDP 전환(run_stage1_e3_nuim_ddp2_switch_20261105.sh)·S1_MODE 는 폐기(#이전 S1_MODE=1gpu|ddp2).
#   (2) 2단계 = GPU3 1장 8 × 누적 6(configs/navsim/v2_teacher/stage2/train_e3_nuim.py (6)), load_from = 1단계 DDP2 의
#       iter_87102_ema.pth(config 값; 시작 즉시 1단계 config max_iters 와 대조).
#   (3) 1단계 전 대기(순서대로): NAVSIM 교사 캐시(wait_cache) → navhard 교사 캐시 _DONE(wait_navhard)
#       → 학생 소스 패치 표식 results/.student_patch_v2_applied
#       → [RESCORE_FIX_NOT_REQUIRED_FOR_S1=0 일 때만] results/.rescore_fix_applied (기본 1 = 기다리지 않음: rescore 는 추론 시
#         계획 선택에만 쓰이고 1단계 학습·1단계 평가는 계획을 쓰지 않는다)
#       → GPU1 비어 있음 + run_mcmc_sft_ 프로세스 없음 + results/.mcmc_sft_chain.lock 비어 있음(flock -n), 5분 간격 2회 연속
#       → GPU3 비어 있음 → torchrun 직전 GPU1·GPU3 재확인.
#       2단계 학습은 rescore 를 기다리지 않는다. 2단계 navtest 추론·EPDMS 는 results/.rescore_fix_applied 가 생길 때까지 기다린다.
#   (4) 검토 반영: set -u 아래 ${VAR:-}, hipad_env.sh 를 스크립트 안에서 source(cv2 libGL), 기존 results/·evaluation/ 폴더
#       덮어쓰기 방지(이 체인이 만든 표식 .chain_navsim_v2_e3_nuim 이 없는 폴더가 이미 있으면 정지), 모든 실패 = 정지,
#       프로세스 정리는 PID(프로세스 그룹 = torchrun PID)로만.
#   (5) CHAIN_DRYRUN=1: 정적 검사 + 각 대기 조건을 1회씩만 확인·기록하고 학습 전에 끝낸다(GPU 사용 없음).
#   사용: setsid nohup bash scripts/navsim/run_v2_teacher_e3_nuim_20261105.sh > results/cloud_gpu13_navsim_v2_teacher_e3_nuim.log 2>&1 < /dev/null &
#   ⚠ 실질 학습 기동은 사용자 승인 사항.
# ---- 이하 종전 머리 주석(2026-11-01 ~ 11-05, 기록용; S1_MODE·1 GPU 1단계 서술은 위 (1) 로 대체) ----
# 수정(2026-11-05): 사용자 결정 "NAVSIM 1단계 = nuImages + E3" — run_v2_teacher_20261101.sh 를 복사해 config·run 이름만 바꾼 새 체인(종전 스크립트 무수정).
#   1단계 configs/navsim/v2_teacher/stage1/{train,test}_e3_nuim.py → results/hipad_navsim_laq_v2_teacher_stage1_e3_nuim
#   2단계 configs/navsim/v2_teacher/stage2/{train,test}_e3_nuim.py → results/hipad_navsim_laq_v2_teacher_stage2_e3_nuim
#   (2단계 load_from = 1단계 iter_<M1>_ema.pth — 시작 즉시 1단계 config 의 max_iters 와 대조, 아래 종전 검사 그대로).
#   수정(2026-11-05): 사용자 결정 — (1) 1단계 27 에폭(max_iters 174,204), 2단계 load_from = iter_174204_ema.pth(아래 대조 검사 그대로).
#     (2) GPU3 순서: NAVSIM 교사 캐시 완료(wait_cache) → navhard 교사 캐시 완료(wait_navhard: data/navsim/laq_cache_navhard/_DONE
#         + extract_teacher_cache_navhard.py 프로세스 없음 + 그 체인 잠금 해제; 그 로그 마지막 단계 줄이 "[중단]" 이면 멈춤) → 1단계.
#     (3) S1_MODE=ddp2: 1단계를 GPU1+GPU3 DDP 로 이어 간 경우(scripts/navsim/run_stage1_e3_nuim_ddp2_switch_20261105.sh 가 끝난 뒤 부른다).
#         S1 = ..._stage1_e3_nuim_ddp2, M1 = 87,102(ddp2 config), 1단계 학습은 하지 않고(끝나 있어야 함) 2단계 load_from 을
#         --cfg-options 로 results/$S1/iter_87102_ema.pth 로 넘긴다(2단계 config 무수정). 기본 S1_MODE=1gpu.
#   ⚠ 독립 검토 2회 전 기동 금지. 이하 종전 머리 주석.
# 수정(2026-11-01): D-3 준비(사용자 지시) — NAVSIM LaQ v2 학생(교사 캐시 7 폴더) 1단계 → 2단계 → navtest 추론·EPDMS 일괄 실행(GPU3).
#   모델: scripts/nuscenes/run_v2_teacher_s2_e3_20261031.sh 와 같은 틀(잠금·끝난 단계 건너뛰기·GPU 빌 때까지 대기·실패 시 정지).
#   0) 사전 검사(시작 즉시): EPDMS 채점에 필요한 devkit 환경변수(NAVSIM_PY_ENV, NAVSIM_DEVKIT_ROOT, OPENSCENE_DATA_ROOT,
#      NUPLAN_MAPS_ROOT, NUPLAN_MAP_VERSION, NAVSIM_EXP_ROOT) — 며칠 학습 뒤 채점에서 멈추지 않도록 먼저 확인.
#      교사 캐시 대기: NAVSIM 교사 체인(scripts/vla_teacher/chain_navsim_teacher_after_qa.sh, GPU3) 로그 마지막 "===== NAVSIM 교사 체인 완료"
#      + data/navsim/laq_cache/_index. 체인이 [중단] 으로 끝나 있으면 멈춘다.
#   1) 1단계 학습  configs/navsim/v2_teacher/stage1/train.py → results/$S1 (EMA 함께 저장)
#   2) 1단계 navtest 추론(원 / EMA) → evaluation/$S1{,_ema}/navsim_pred.pkl (1단계는 계획 손실 0 — EPDMS 채점은 하지 않음)
#   3) 2단계 학습  configs/navsim/v2_teacher/stage2/train.py → results/$S2 — (이전: 기본으로 막혀 있었다(NAVSIM_S2_ALLOW=1 필요):
#      config 주석 "NAVSIM 계획 프레임은 x 가 전진(norm_scale[0]=34), 모듈(plan_diffusion_map.py)은 norm_scale[1] 을 전진축으로 가정 —
#      전진축 옵션이 추가되기 전에는 2단계 학습 금지". 2026-11-01 현재 모듈에 그 옵션이 없다.)
#      수정(2026-11-01): 사용자 지시 — 모듈에 forward_axis 옵션을 넣고(기본 1 = nuScenes·B2D 비트 동일) NAVSIM 2단계 config 를 forward_axis=0
#        (+x 전진)으로 바꿔 금지를 풀었다(NAVSIM_S2_ALLOW 검사 삭제). 근거·수치: TODO.md 2026-11-01, configs/navsim/v2_teacher/stage2/train.py [주의].
#      초기 가중치: (이전) 기본 = config 의 load_from(1단계 원 가중치 latest.pth). S2_INIT=ema 이면 1단계 EMA 가중치.
#      수정(2026-11-01): 사용자 결정 — 2단계 시작 = 1단계 EMA(B2D D안과 같은 기본). 기본 S2_INIT=ema(config load_from =
#        results/$S1/iter_<1단계 max_iters>_ema.pth, 1단계 추론 단계에서 만든 변환본), S2_INIT=raw 이면 1단계 원 가중치(iter_<M1>.pth).
#   4) 2단계 navtest 추론 + EPDMS(원 / EMA) → evaluation/$S2{,_ema}/{navsim_pred.pkl,epdms/}
#   # 수정(2026-11-02, 독립 검토 2건): 순서 = 1단계 학습 → EMA 변환 → 2단계 학습 → 1단계 추론 → 2단계 추론·EPDMS. 보고 가중치 = EMA(사전 고정, 원 가중치 함께 보고;
#     navtest 는 시험 분할이라 원·EMA 중 고르지 않는다). EPDMS = tools/navsim/run_navsim_eval_cpu8.sh(워커 8, 캐시 재생성 금지)를
#     scripts/navsim/navsim_env.sh 를 source 한 하위 셸에서 부른다(run_navsim_eval.sh 는 워커 상한이 없어 CPU 128 개를 다 씀 — 금지).
#     먼저 source /home1/irteam/data-vol1/hipad_env.sh (navsim_env.sh 는 스크립트가 알아서 하위 셸에서만 쓴다).
#   (이전 스크립트의 사용 줄) setsid nohup bash scripts/navsim/run_v2_teacher_20261101.sh > results/cloud_gpu3_navsim_v2_teacher.log 2>&1 < /dev/null &
#   ⚠ 실질 학습 기동은 사용자 승인 사항.
# 수정(2026-11-06): hipad_env.sh 를 스크립트 안에서 source(빠뜨리면 cv2 가 libGL.so.1 을 못 찾음; set -u 전에 — 그 파일은 미정의 변수 검사 없이 작성됨)
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh source 실패"; exit 1; }
export MAX_RETRY=${MAX_RETRY:-3}   # 수정(2026-11-11): common.sh 기본 20 대신 3
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
export CUDA_DEVICE_ORDER=PCI_BUS_ID    # 수정(2026-11-11): 검토 2건 — 1단계 실행 스크립트와 같은 번호 순서
export CUDA_VISIBLE_DEVICES=3          # 2단계·추론 = GPU3. 1단계 torchrun 에만 1,3 을 따로 준다.
export OMP_NUM_THREADS=8               # 수정(2026-11-06): 고정 #이전 ${OMP_NUM_THREADS:-8}
GPU=3
S1_GPUS=1,3                            # 수정(2026-11-06): 1단계 DDP2
S1_MASTER_PORT=29687                   # 수정(2026-11-09): vz0 — 29681(옛)·29683(B2D)·29685(gtfilt)·29697(진단)과 겹치지 않음
DRY=${CHAIN_DRYRUN:-0}                 # 수정(2026-11-06): 1 = 대기 조건 1회 확인 후 학습 전에 끝냄
C=configs/navsim/v2_teacher
S1=hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0_b32   # 수정(2026-11-11): b32 #이전 ..._gtfilt_vz0 # 수정(2026-11-09): vz0 #이전 ..._ddp2_gtfilt
S1_CFG=$C/stage1/train_e3_nuim_ddp2_gtfilt_vz0_b32.py   # 수정(2026-11-11): b32 # 수정(2026-11-09): vz0
S2_CFG=$C/stage2/train_e3_nuim_gtfilt_vz0_b32.py       # 수정(2026-11-11): b32 # 수정(2026-11-09): vz0
T1_CFG=$C/stage1/test_e3_nuim_gtfilt_vz0_b32.py        # 수정(2026-11-11): b32 # 수정(2026-11-09): vz0 평가 짝 #이전 $C/stage1/test_e3_nuim.py(하드코딩)
T2_CFG=$C/stage2/test_e3_nuim_gtfilt_vz0_b32.py        # 수정(2026-11-11): b32 # 수정(2026-11-09): vz0 평가 짝 #이전 $C/stage2/test_e3_nuim.py(하드코딩)
NAVHARD_DIR=/home1/irteam/data-vol1/src/HiP-AD/data/navsim/laq_cache_navhard   # 수정(2026-11-05): navhard 교사 캐시 완료 대기
NAVHARD_LOG=results/vla_teacher/navhard_teacher_cache_20261105.log
NAVHARD_LOCK=results/.navhard_teacher_cache_20261105.lock
PATCH_MARK=results/.student_patch_v2_applied        # 수정(2026-11-06): 학생 소스 패치 적용 표식(다른 작업이 만든다)
RESCORE_MARK=results/.rescore_fix_applied           # 수정(2026-11-06): rescore 수정 표식 — 2단계 추론·EPDMS 전 필수
RESCORE_S1_EXEMPT=${RESCORE_FIX_NOT_REQUIRED_FOR_S1:-1}   # 수정(2026-11-06): 1 = 1단계는 rescore 표식을 기다리지 않음(기본)
MCMC_LOCK=results/.mcmc_sft_chain.lock              # 수정(2026-11-06): nuScenes MCMC SFT 체인(GPU1) 잠금
OWN_MARK=.chain_navsim_v2_e3_nuim_gtfilt_vz0_b32        # 수정(2026-11-11): b32 # 수정(2026-11-09): vz0 — gtfilt 체인 폴더를 자기 것으로 보지 않게
S2=hipad_navsim_laq_v2_teacher_stage2_e3_nuim_gtfilt_vz0_b32   # 수정(2026-11-11): b32 # 수정(2026-11-09): vz0
OLD_S1=hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2   # 수정(2026-11-09): 옛 발산 런 — 가리키기 검사용으로만(읽기·재개 없음)
OLD_CHAIN_RE='^(/usr)?(/bin/)?bash [^ ]*run_v2_teacher_e3_nuim_(20261105|gtfilt_20261109|gtfilt_vz0_20261109)\.sh'   # 수정(2026-11-11): vz0 체인(같은 GPU3)도
#이전   # 수정(2026-11-09): 옛·gtfilt 체인
CHAIN_LOG=results/vla_teacher/navsim_teacher_chain.log
CACHE=data/navsim/laq_cache
INFOS=data/infos/navsim_20261019/navsim_navtest.pkl
PYB=$(dirname "$PY")
S2_INIT=${S2_INIT:-ema}   # 수정(2026-11-01): 사용자 결정 — 기본 ema(1단계 EMA 로 2단계 시작). ema | raw(1단계 원 가중치 iter_<M1>.pth)
case "$S2_INIT" in ema|raw) ;; *) die "S2_INIT=$S2_INIT (ema 또는 raw)" ;; esac
[ "$S2_INIT" = raw ] && S2=${S2}_s1raw  # 수정(2026-11-02, 독립 검토 2건): raw 비교는 다른 폴더
case "$RESCORE_S1_EXEMPT" in 0|1) ;; *) die "RESCORE_FIX_NOT_REQUIRED_FOR_S1=$RESCORE_S1_EXEMPT (0 또는 1)" ;; esac
[ -x "$PYB/torchrun" ] || die "torchrun 없음: $PYB/torchrun"
exec 7>"results/.${S2}_chain.lock"; flock -n 7 || die "이 스크립트가 이미 실행 중"
check_gpu 0
NAVSIM_ENV_SH=scripts/navsim/navsim_env.sh
( source $NAVSIM_ENV_SH
  [ -x "${NAVSIM_PY:-}" ] && [ -d "${NAVSIM_DEVKIT_ROOT:-}" ] && [ -d "${NUPLAN_MAPS_ROOT:-}" ] && [ -d "${OPENSCENE_DATA_ROOT:-}" ] \
      && ls "${NAVSIM_METRIC_CACHE:-/nonexistent}"/metadata/*.csv >/dev/null 2>&1 ) || die "NAVSIM 채점 환경 확인 실패($NAVSIM_ENV_SH: python·devkit·지도·openscene·지표 캐시 metadata)"
[ -f "$INFOS" ] || die "navtest infos 없음: $INFOS"

cfg_val() {  # $1 config, $2 파이썬 식(c = Config) — custom_imports 없이 값만 읽는다
    $PY - "$1" "$2" <<'PYEOF'
import sys
from mmcv import Config
c = Config.fromfile(sys.argv[1], import_custom_modules=False)
print(eval(sys.argv[2]))
PYEOF
}

# 수정(2026-11-06): 대기 공통 — $1 이름, $2 간격(초), $3.. 확인 명령(0 = 준비됨). DRY 면 1회만 확인·기록하고 돌아간다.
wait_until() {
    local name=$1 iv=$2; shift 2
    while : ; do
        if "$@"; then log "[대기 통과] $name"; return 0; fi
        if [ "$DRY" = 1 ]; then log "[DRYRUN] $name: 아직 준비 안 됨(실제 실행이면 ${iv}초 간격으로 대기)"; return 0; fi
        log "$name 대기 → ${iv}초 뒤 다시 확인"; sleep "$iv"
    done
}

cache_ready() {
    local last=""
    [ -f "$CHAIN_LOG" ] || { log "  교사 체인 로그 없음: $CHAIN_LOG"; return 1; }
    # 수정(2026-11-02, 독립 검토 2건): 체인 die 줄("[시각] [중단] ...")만 중단으로 본다
    last=$(grep -E "^\[[^]]+\] (=====|\[중단\])" "$CHAIN_LOG" | tail -1 || true)
    case "$last" in
        *"===== NAVSIM 교사 체인 완료"*) [ -d "$CACHE/_index" ] || die "체인 완료인데 $CACHE/_index 가 없다"; log "  교사 캐시: $last"; return 0 ;;
        *"[중단]"*) die "NAVSIM 교사 체인이 중단돼 있다: $last — 체인 재기동·완료 후 이 스크립트를 다시 실행" ;;
    esac
    log "  교사 체인 미완료: ${last:-완료/중단 줄 없음}"; return 1
}

navhard_ready() {  # 수정(2026-11-05): 사용자 결정 — navhard 교사 캐시 완료(_DONE + 추출 프로세스 없음 + 그 체인 잠금 해제)
    local last=""
    last=$(grep -E "^\[[^]]+\] " "$NAVHARD_LOG" 2>/dev/null | tail -1 || true)
    case "$last" in *"[중단]"*) die "navhard 교사 캐시 체인이 중단돼 있다: $last — 그 체인 재기동·완료 후 다시 실행" ;; esac
    if [ -f "$NAVHARD_DIR/_DONE" ] && ! pgrep -f "extract_teacher_cache_navhard.py" > /dev/null \
       && ( exec 9>>"$NAVHARD_LOCK"; flock -n 9 ); then
        return 0
    fi
    log "  navhard: _DONE $( [ -f "$NAVHARD_DIR/_DONE" ] && echo 있음 || echo 없음 ), 추출 프로세스 $(pgrep -fc extract_teacher_cache_navhard.py || true) 개, 마지막 줄: ${last:0:120}"
    return 1
}

mark_ready() { [ -f "$1" ] || { log "  표식 없음: $1"; return 1; }; }   # 수정(2026-11-06)
S1_RUNNER_RE='^(/usr)?(/bin/)?bash [^ ]*run_s1_vz0_b32_ddp2_g13_20261110\.sh'   # 수정(2026-11-11)
s1_done() {  # 수정(2026-11-11): 1단계 본 학습 끝 — 실행 스크립트 없음 + launcher.log 마지막 줄 rc=0 + 마지막 체크포인트·EMA 있음
    local wd=results/$S1 last
    if pgrep -f "$S1_RUNNER_RE" > /dev/null; then log "  1단계 실행 스크립트 진행 중(PID $(pgrep -f "$S1_RUNNER_RE" | tr '\n' ' '))"; return 1; fi
    last=$(tail -n 1 "$wd/launcher.log" 2>/dev/null || true)
    case "$last" in
        *"train 프로세스 종료 rc=0") ;;
        *"train 프로세스 종료 rc="*) die "1단계 본 학습 비정상 종료: $last — 원인 확인 전에는 2단계로 가지 않음" ;;
        *) log "  launcher.log 마지막 줄이 종료 줄이 아니다: ${last:0:160} (1단계 train.py 프로세스 $(pgrep -fc 'tools/train.py configs/navsim/v2_teacher/stage1/train_e3_nuim_ddp2_gtfilt_vz0_b32' || true) 개)"; return 1 ;;   # 수정(2026-11-11): 검토 지적 — 실행 스크립트만 죽은 경우 확인용
    esac
    [ -f "$wd/iter_$M1.pth" ] && [ -f "$wd/ema_iter_$M1.pth" ] || die "1단계 rc=0 인데 $wd/iter_$M1.pth / ema_iter_$M1.pth 가 없다"
    return 0
}

gpu_idle() {  # 수정(2026-11-06): $1 GPU 번호 — 계산 프로세스 0 개면 0
    local a
    a=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || die "nvidia-smi 실패(GPU$1)"
    [ -z "$a" ] && return 0
    log "  GPU$1 사용 중(PID $(echo $a | tr '\n' ' '))"; return 1
}

mcmc_idle() {  # 수정(2026-11-06): GPU1 비어 있음 + run_mcmc_sft_ 프로세스 없음 + MCMC 잠금 비어 있음
    local ok=0
    gpu_idle 1 || ok=1
    # 수정(2026-11-06): 검토2 — 문자열만 포함한 남의 셸 명령에 걸리지 않도록 실행 중인 체인 셸만 잡음(줄 머리 고정)
    # 수정(2026-11-09): nuScenes MCMC 체인만(scripts/nuscenes/run_mcmc_sft_*.sh). NAVSIM MCMC 체인(run_mcmc_sft_navsim.sh)은 GPU3 전용·2단계 뒤라 제외
    #   #이전 '^(/usr)?(/bin/)?bash [^ ]*run_mcmc_sft_'(NAVSIM MCMC 체인까지 잡음)
    local mp
    mp=$(pgrep -af '^(/usr)?(/bin/)?bash [^ ]*run_mcmc_sft_' | grep -v 'run_mcmc_sft_navsim\.sh' | awk '{print $1}' | tr '\n' ' ' || true)
    if [ -n "${mp// /}" ]; then log "  nuScenes run_mcmc_sft_ 프로세스: $mp"; ok=1; fi
    # 수정(2026-11-09): 옛 NAVSIM 체인(같은 GPU1+3)이 돌고 있으면 기다린다
    if pgrep -f "$OLD_CHAIN_RE" > /dev/null; then log "  옛 NAVSIM 체인 실행 중: $(pgrep -f "$OLD_CHAIN_RE" | tr '\n' ' ')"; ok=1; fi
    if [ -e "$MCMC_LOCK" ] && ! ( exec 9<"$MCMC_LOCK"; flock -n 9 ); then log "  $MCMC_LOCK 잠김"; ok=1; fi
    return $ok
}

gpu1_mcmc_free_twice() {  # 수정(2026-11-06): MCMC 체인 단계 사이 빈틈을 놓치지 않도록 5분 간격 2회 연속
    mcmc_idle || return 1
    [ "$DRY" = 1 ] && return 0
    sleep 300; mcmc_idle
}

wait_gpu_free() { wait_until "GPU$GPU 비어 있음" 600 gpu_idle $GPU; }

claim_dir() {  # 수정(2026-11-06): 덮어쓰기 방지 — 이 체인 표식 없는 기존 폴더면 정지, 아니면 만들고 표식
    local d=$1
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다(표식 $OWN_MARK 없음) — 덮어쓰지 않음"; fi
    [ "$DRY" = 1 ] && return 0
    mkdir -p "$d"; [ -f "$d/$OWN_MARK" ] || echo "$(date) $0 pid $$" > "$d/$OWN_MARK"
}

train_s1_ddp2() {  # 수정(2026-11-06): 1단계 DDP2(GPU1+3) 처음부터 / latest.pth 가 있으면 그 체크포인트에서 재개
    local wd=results/$S1 try=0 rc tlog R n TP
    if [ -f "$wd/iter_$M1.pth" ] && [ -f "$wd/ema_iter_$M1.pth" ]; then log "$S1 학습 이미 완료(iter_$M1·ema_iter_$M1 있음) — 학습 단계 넘어감"; return 0; fi
    check_fp32 "$S1_CFG"
    while : ; do
        local args=(--launcher pytorch --no-validate --work-dir "$wd" --seed 0)
        R=none
        if [ -e "$wd/latest.pth" ]; then
            R=$(readlink -f "$wd/latest.pth"); n=$(basename "$R" .pth); n=${n#iter_}
            # 수정(2026-11-09): 재개 대상은 이 런 폴더 안 파일만(옛 발산 런 iter_3226 등 다른 폴더 재개 금지)
            [ "$(dirname "$R")" = "$(readlink -f "$wd")" ] || die "재개 체크포인트 $R 가 $wd 밖에 있다 — 재개하지 않음"
            case "$R" in *"/$OLD_S1/"*) die "재개 체크포인트 $R 가 옛 발산 런 폴더다 — 재개하지 않음" ;; esac
            [ -f "$wd/ema_iter_$n.pth" ] || die "재개 체크포인트 $R 의 EMA 짝(ema_iter_$n.pth)이 없다"
            args+=(--resume-from "$R")
        fi
        # torchrun 직전 재확인(대기 통과 후 다른 작업이 들어왔을 수 있음)
        # 수정(2026-11-06): 검토2 — 바쁘면 die 대신 다시 대기(재시도 직후 GPU 해제 지연·다른 작업 진입 대응)
        until gpu_idle 1 && gpu_idle 3 && mcmc_idle; do log "torchrun 직전 GPU1/GPU3 또는 MCMC 체인 사용 중 — 10분 뒤 재확인"; sleep 600; done
        tlog="$wd/train_stdout_try${try}_$(date +%m%d_%H%M%S).log"  # 수정(2026-11-06): 검토2 — 체인 재기동 시 이전 로그 덮어쓰기 방지
        log "TRAIN(DDP2 GPU$S1_GPUS, port $S1_MASTER_PORT) $S1_CFG → $wd (try $try/$MAX_RETRY, resume=$R)"
        CUDA_VISIBLE_DEVICES=$S1_GPUS OMP_NUM_THREADS=8 setsid "$PYB/torchrun" --nproc_per_node=2 --master_port=$S1_MASTER_PORT \
            tools/train.py "$S1_CFG" "${args[@]}" > "$tlog" 2>&1 < /dev/null 7>&- &
        TP=$!; rc=0; wait $TP || rc=$?
        # 남은 rank·로더 워커 정리 = torchrun PID 의 프로세스 그룹(setsid 로 PID = 그룹 번호)만
        kill -TERM -- -$TP 2>/dev/null || true; sleep 30; kill -KILL -- -$TP 2>/dev/null || true
        [ $rc -eq 0 ] && [ -f "$wd/iter_$M1.pth" ] && [ -f "$wd/ema_iter_$M1.pth" ] && { log "TRAIN DONE $wd"; return 0; }
        [ $rc -eq 0 ] && die "$S1: torchrun rc=0 인데 iter_$M1.pth / ema_iter_$M1.pth 가 없다($tlog)"
        if tail -n 400 "$tlog" | grep -qiE "FloatingPointError|fp16 strict|non-finite|nan or inf|비유한|is not finite|유한하지 않|EMA 파일이 없다|EMA\] .*맞지 않다|EMA\] .*설정이 지금과 다르다"; then
            die "$S1 수치 문제 또는 EMA 재개 오류로 정지(rc=$rc, $tlog) — 재개하지 않음"
        fi
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "$S1 재시도 초과 rc=$rc ($tlog)"
        [ -e "$wd/latest.pth" ] || die "$S1 비정상 종료 rc=$rc, 재개할 latest.pth 없음(첫 에폭 전 실패) — 원인 확인 후 수동 재시작($tlog)"
        log "$S1 비정상 종료 rc=$rc → 60초 후 재개 ($try/$MAX_RETRY)"; sleep 60
    done
}

train_stage() {  # $1 config, $2 run 이름, $3 max_iters, [나머지 = run_train 추가 인자] — GPU3 1장
    local cfg=$1 run=$2 mi=$3 wd=results/$2; shift 3
    if [ -f "$wd/iter_$mi.pth" ] && [ -f "$wd/ema_iter_$mi.pth" ]; then log "$run 학습 이미 완료 — 학습 단계 넘어감"; return 0; fi
    wait_gpu_free
    run_train "$cfg" "$wd" "$@" || die "$run 학습 실패"
    [ -f "$wd/iter_$mi.pth" ] && [ -f "$wd/ema_iter_$mi.pth" ] || die "$run: iter_$mi.pth / ema_iter_$mi.pth 가 없다"
}

infer_one() {  # $1 test config, $2 ckpt, $3 출력 폴더, $4 epdms(1/0)
    local tcfg=$1 ck=$2 out=$3 ep=$4
    claim_dir "$out"
    if [ ! -f "$out/.infer_done" ]; then
        strict_check "$tcfg" "$ck"   # 수정(2026-11-09): vz0 체크포인트 ↔ 평가 config 모양 일치(vel_fc 입력 2) 확인
        wait_gpu_free
        run_eval "$tcfg" "$ck" "$out" || die "$out 추론 실패"
        [ -f "$out/navsim_pred.pkl" ] || die "$out/navsim_pred.pkl 이 없다"
        touch "$out/.infer_done"
    fi
    if [ "$ep" = 1 ] && [ ! -f "$out/.epdms_done" ]; then
        log "EPDMS 채점(워커 8, $NAVSIM_ENV_SH) → $out/epdms"
        ( source $NAVSIM_ENV_SH && bash tools/navsim/run_navsim_eval_cpu8.sh "$out/navsim_pred.pkl" "$out/epdms" "$INFOS" ) || die "$out EPDMS 채점 실패"
        touch "$out/.epdms_done"
    fi
}

ema_convert() {  # $1 학습 config, $2 run, $3 iter — EMA 변환(CPU)
    local cfg=$1 run=$2 mi=$3 wd=results/$2
    [ -f "$wd/iter_${mi}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" "$mi" --config "$cfg" || die "$run EMA 변환 실패"
    [ -f "$wd/iter_${mi}_ema.pth" ] || die "$run: iter_${mi}_ema.pth 가 없다"
}
strict_check() {  # 수정(2026-11-09): $1 test/학습 config, $2 ckpt — mmcv load_checkpoint(strict=False)가 조용히 넘기는 키 누락·모양 불일치를 막는다
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. $PY tools/navsim/grpo/check_load.py --config "$1" --ckpt "$2" || die "엄격 적재 실패: $1 ← $2"
}

infer_both() {  # $1 test config, $2 학습 config, $3 run, $4 iter, $5 epdms(1/0)
    local tcfg=$1 cfg=$2 run=$3 mi=$4 ep=$5 wd=results/$3
    infer_one "$tcfg" "$wd/iter_$mi.pth" "evaluation/$run" "$ep"
    ema_convert "$cfg" "$run" "$mi"
    infer_one "$tcfg" "$wd/iter_${mi}_ema.pth" "evaluation/${run}_ema" "$ep"
    log "$run 추론 완료: evaluation/$run, evaluation/${run}_ema"
}

M1=$(cfg_val $S1_CFG "c.runner.max_iters") || die "1단계 config 읽기 실패"
M2=$(cfg_val $S2_CFG "c.runner.max_iters") || die "2단계 config 읽기 실패"
LF=$(cfg_val $S2_CFG "c.load_from") || die "2단계 load_from 읽기 실패"
log "=== NAVSIM v2 교사 학생 일괄 실행 시작 (1단계 DDP2 GPU$S1_GPUS $S1 max_iters $M1 / 2단계 GPU$GPU $S2 max_iters $M2, S2_INIT=$S2_INIT, DRYRUN=$DRY) ==="

# 시작 즉시 정적 검사
[ "$M1" = 43551 ] || die "1단계 DDP2 b32 config max_iters=$M1 (43,551 이어야 한다)"   # 수정(2026-11-11): b32 #이전 87102   # 수정(2026-11-06)
[ "$M2" = 129060 ] || die "2단계 config max_iters=$M2 (8 × 6 → 129,060 이어야 한다)"   # 수정(2026-11-06)
if [ "$S2_INIT" = ema ] && [ "${LF#./}" != "results/$S1/iter_${M1}_ema.pth" ]; then
    die "2단계 config load_from($LF) != results/$S1/iter_${M1}_ema.pth(1단계 DDP2 max_iters $M1 의 EMA 변환본)"
fi
FA=$(cfg_val $S2_CFG "c.model.head.onedecoder_head.plan_diffusion.get('forward_axis', 1)") || die "2단계 forward_axis 읽기 실패"
[ "$FA" = 0 ] || die "NAVSIM 2단계 config 의 plan_diffusion.forward_axis=$FA (NAVSIM 계획 좌표는 +x 전진 → 0 이어야 한다)"
[ "$S1" != "$OLD_S1" ] || die "S1 이 옛 발산 런 이름이다"   # 수정(2026-11-09)
case "$LF" in *"/$OLD_S1/"*) die "2단계 load_from($LF)이 옛 발산 런 폴더를 가리킨다" ;; esac   # 수정(2026-11-09)
GF=$(cfg_val $S1_CFG "[p['type'] for p in c.data.train.pipeline if p['type'] in ('ObjectHeightRangeFilter','CameraFOVObjectFilter')]") || die "1단계 파이프라인 읽기 실패"
[ "$GF" = "['ObjectHeightRangeFilter', 'CameraFOVObjectFilter']" ] || die "1단계 train 파이프라인 GT 필터 이상: $GF"   # 수정(2026-11-09)
GF2=$(cfg_val $S2_CFG "[p['type'] for p in c.data.train.pipeline if p['type'] in ('ObjectHeightRangeFilter','CameraFOVObjectFilter')]") || die "2단계 파이프라인 읽기 실패"
[ "$GF2" = "['ObjectHeightRangeFilter', 'CameraFOVObjectFilter']" ] || die "2단계 train 파이프라인 GT 필터 이상: $GF2"   # 수정(2026-11-09)
for f in $S1_CFG $S2_CFG $T1_CFG $T2_CFG; do   # 수정(2026-11-09): vz0 두 줄 override 가 4개 config 모두에 있는지
    VZ=$(cfg_val $f "(c.model.head.onedecoder_head.det_refine_layer.get('vz_mode','free'), c.model.head.onedecoder_head.det_anchor_encoder.get('vel_dims', 3))") || die "$f vz 설정 읽기 실패"
    [ "$VZ" = "('zero', 2)" ] || die "$f 의 (vz_mode, vel_dims)=$VZ — ('zero', 2) 이어야 한다"
done
case "$LF" in *"/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt/"*) die "2단계 load_from($LF)이 gtfilt(VZ 자유) 런을 가리킨다" ;; esac
for f in $T1_CFG $T2_CFG; do   # 평가 출력 접두어도 분리
    JP=$(cfg_val $f "c.evaluation.jsonfile_prefix") || die "$f jsonfile_prefix 읽기 실패"
    case "$JP" in *_gtfilt_vz0_b32) ;; *) die "$f jsonfile_prefix=$JP (…_gtfilt_vz0_b32 이어야 한다)" ;; esac   # 수정(2026-11-11): b32
done
# 수정(2026-11-11): results/$S1 은 1단계 실행 스크립트 폴더라 제외 #이전 for d in results/$S1 results/$S2 evaluation/$S1 ...
for d in results/$S2 evaluation/$S1 evaluation/${S1}_ema evaluation/$S2 evaluation/${S2}_ema; do
    if [ -e "$d" ] && [ ! -f "$d/$OWN_MARK" ]; then die "$d 가 이미 있고 이 체인이 만든 폴더가 아니다 — 덮어쓰지 않음"; fi
done

# 1단계 전 대기
wait_until "NAVSIM 교사 캐시" 1800 cache_ready
wait_until "navhard 교사 캐시" 600 navhard_ready
wait_until "학생 패치 표식 $PATCH_MARK" 600 mark_ready "$PATCH_MARK"
if [ "$RESCORE_S1_EXEMPT" = 1 ]; then
    log "rescore 표식은 1단계 전 확인하지 않음(RESCORE_FIX_NOT_REQUIRED_FOR_S1=1; 2단계 추론 전에 확인) — 현재 $( [ -f "$RESCORE_MARK" ] && echo 있음 || echo 없음 )"
else
    wait_until "rescore 표식 $RESCORE_MARK(1단계 전)" 600 mark_ready "$RESCORE_MARK"
fi
# 수정(2026-11-11): 2단계는 GPU3 만 쓴다 — GPU1·nuScenes MCMC 체인 대기 대신 1단계 본 학습 종료를 기다린다
#이전 wait_until "GPU1 + nuScenes MCMC SFT 체인·옛 NAVSIM 체인 없음(5분 간격 2회)" 600 gpu1_mcmc_free_twice
wait_until "1단계 본 학습(GPU1+3) 종료" 300 s1_done
if pgrep -f "$OLD_CHAIN_RE" > /dev/null; then die "옛 NAVSIM 체인 실행 중: $(pgrep -f "$OLD_CHAIN_RE" | tr '\n' ' ') — 같은 GPU3"; fi
wait_until "GPU3 비어 있음" 600 gpu_idle 3
if [ "$DRY" = 1 ]; then
    wait_until "(2단계 추론 전) rescore 표식 $RESCORE_MARK" 1800 mark_ready "$RESCORE_MARK"
    log "=== DRYRUN 끝: 학습·추론 없이 종료 ==="; exit 0
fi

# 수정(2026-11-11): 1단계 학습은 run_s1_vz0_b32_ddp2_g13_20261110.sh 가 했다 #이전 claim_dir results/$S1; train_s1_ddp2
ema_convert $S1_CFG "$S1" "$M1"

S2_ARGS=()
if [ "$S2_INIT" = ema ]; then
    [ -f "$LF" ] || die "1단계 EMA 가중치 없음: $LF"
    # 수정(2026-11-09, 검토 B 재검토): 1단계 체크포인트가 vz0 1단계 구조와 완전히 일치하는지 확인한다(1단계 평가 config T1_CFG 로).
    #   2단계 config 로 엄격 적재하면 안 된다 — 2단계에만 있는 키 135개(b32 실측 136개)(ego_input_encoder·motion_anchor 등)가 빠져 정상 경로에서도
    #   반드시 실패한다(2단계는 원래 비엄격 load_from 으로 새 모듈을 초기화). 2단계 vel_fc 모양은 위 정적 검사((vz_mode, vel_dims)=('zero', 2))가 보장.
    strict_check $T1_CFG "$LF"                       # ema 분기
else
    [ -f "results/$S1/iter_$M1.pth" ] || die "1단계 원 가중치 없음: results/$S1/iter_$M1.pth"
    strict_check $T1_CFG "results/$S1/iter_$M1.pth"  # raw 분기
    S2_ARGS=(--cfg-options "load_from=./results/$S1/iter_$M1.pth")
fi
claim_dir results/$S2
train_stage $S2_CFG "$S2" "$M2" ${S2_ARGS[@]+"${S2_ARGS[@]}"}
infer_both $T1_CFG $S1_CFG "$S1" "$M1" 0  # 1단계 추론(계획 미사용 → rescore 무관) — vz0 짝 config
wait_until "(2단계 추론 전) rescore 표식 $RESCORE_MARK" 1800 mark_ready "$RESCORE_MARK"   # 수정(2026-11-06)
infer_both $T2_CFG $S2_CFG "$S2" "$M2" 1   # vz0 짝 config
log "=== 완료: evaluation/{$S2,${S2}_ema}/epdms ==="
