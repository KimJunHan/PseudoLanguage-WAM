#!/bin/bash
# 수정(2026-11-17): 사용자 지시(교사 토큰 3D 탐침 결과 뒤) — 5 일 체인 전 파일럿(GPU3, 전체 ≤ 4 h).
#   0) 가상 센서 정답 만들기(CPU, train 28,130 + val 6,019, 끝난 것 재사용) → 1) 동결 LaQ-AD 최종 모델(MCMC SFT 시드 0 EMA) 위에서
#   생성기 4 개(언어만 / 언어 + 카메라 / 카메라만 / 자차 상태만)를 같은 배치로 5,000 iter 학습 → val 전체 평가(+ 사전 분포·언어 섞기 기준선).
#   설계·판정 기준: docs/pseudo_sensor_from_language_20261117.md 11 절.
#   GPU3 사용 조건: 기본은 여유 VRAM ≥ 20 GiB(파일럿 스모크 실측 최대 할당 6.9 GiB 의 약 3 배). WAIT_EMPTY=1 이면 compute 프로세스가 0 개일 때까지 기다린다.
#   사용(검토 2회 + 사용자 승인 뒤):
#     setsid nohup bash scripts/nuscenes/pilot_pseudo_sensor_20261117.sh > results/cloud_gpu3_pseudo_sensor_pilot.log 2>&1 < /dev/null &
#   ITERS(기본 5000), OUT(기본 results/pseudo_sensor_pilot_20261117), TARGET_WORKERS(기본 8).
#   수정(2026-11-17, 파일럿 검토 지적 2·3): CPU 할당량 포화 → 스레드 1 개 고정·작업자 축소, 결과가 이미 있으면 시작하지 않는다.
G=3
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
PST=data/nuscenes/pseudo_sensor_bev48
OUT=${OUT:-results/pseudo_sensor_pilot_20261117}
CK=results/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s0/iter_7032_ema.pth
exec 7>"results/.pilot_pseudo_sensor.lock"; flock -n 7 || die "파일럿이 이미 실행 중"
[ -f "$CK" ] || die "없음: $CK"
[ -f "$OUT/pilot_results.json" ] && die "$OUT/pilot_results.json 이 이미 있다 — OUT 을 바꿀 것"
check_gpu 0

NT=$(ls "$PST" 2>/dev/null | grep -c '\.npy$' || true)
if [ "$NT" -lt 34149 ] || [ ! -f "$PST/prior_train.npz" ]; then
    log "가상 센서 정답 만들기($PST, 현재 $NT / 34,149) — CPU"
    CUDA_VISIBLE_DEVICES="" $PY tools/pseudo_sensor/build_bev_targets.py --split train val --out "$PST" \
        --workers "${TARGET_WORKERS:-8}" 2>&1 | tee -a results/pseudo_sensor_bev48_build.log || die "정답 만들기 실패"
    NT=$(ls "$PST" | grep -c '\.npy$')
    [ "$NT" -ge 34149 ] && [ -f "$PST/prior_train.npz" ] || die "정답 수 $NT < 34,149 또는 prior_train.npz 없음"
fi
log "정답 $NT 개 확인"

if [ "${WAIT_EMPTY:-0}" = 1 ]; then
    while [ -n "$(nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader)" ]; do log "GPU$G 사용 중 → 10분 뒤"; sleep 600; done
else
    wait_gpu 20 "파일럿"
fi
mkdir -p "$OUT"
$PY tools/pseudo_sensor/pilot.py --checkpoint "$CK" --target-root "$PST" --iters "${ITERS:-5000}" --workers 6 --out "$OUT" 2>&1 \
    | tee "$OUT/pilot.log" || die "파일럿 실패"
log "=== 파일럿 완료: $OUT/pilot_table.md ==="
