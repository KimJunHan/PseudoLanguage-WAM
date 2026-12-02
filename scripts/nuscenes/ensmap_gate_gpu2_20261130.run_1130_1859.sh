#!/bin/bash
# 수정(2026-11-30): 새 파일 — 언어 앙상블 교사 지도 증류 관문(사전 등록 docs/nusc_gpu2_direction_20261130.md §0). 사용자 결정 11-30 "GPU 2번에서 진행".
#   GPU2 단독. 4 학습(B·E × 시드 0·1, 6,000 iter, 언어 + DN 1단계 최종 EMA 에서 시작)을 GPU2 에 함께 띄운다(갈래당 ≈ 20–21 GB).
#   각 학습 → EMA 변환(iter 6000) → train 부분집합 결정적 추론(GPU2) → CPU 평가 → 판정(tools/ens_map_distill/decide_gate.py).
#   보호: 시작 때 GPU2 에 다른 연산 프로세스·CarlaUE4(-graphicsadapter=2)가 있으면 멈춘다. STOP 파일(results/nusc_gpu2_direction_20261130/STOP).
#   학습 실패는 run_train 의 재개 루프(체크포인트에서 이어 감)만 쓰고, 그 밖 실패는 그 갈래를 멈춘다(건너뛰기·무시 없음). 실행은 사본으로.
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
source scripts/common.sh
set -o pipefail
D=results/nusc_gpu2_direction_20261130
STOP=$D/STOP
G=configs/nuscenes/dn_final/lang_ensmap_gate
TE=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
IT=6000
mkdir -p "$D"
exec 7>"$D/.lock"; flock -n 7 || die "이미 실행 중"
log "=== 앙상블 지도 증류 관문 시작(GPU2, pid $$) ==="
u=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
n=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$u")
[ "$n" = 0 ] || die "GPU2 에 연산 프로세스 $n 개 — 시작 안 함"
pgrep -f "CarlaUE4.*graphicsadapter=2" > /dev/null && die "GPU2 에 CarlaUE4 — 시작 안 함"
[ -f results/hipad_nusc_dnfinal_lang_stage1_final_ema.pth ] || die "시작 가중치 없음"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 FULL=1 $PY tools/ens_map_distill/test_cpu.py > "$D/test_cpu.log" 2>&1 || die "CPU 시험 실패($D/test_cpu.log)"
log "CPU 시험 ALL PASS"

run_one() {   # run_one <B|E> <seed>
    local a=$1 s=$2 cfg wd ev
    case $a in B) cfg=$G/arm_base.py; wd=results/ensmap_gate_arm_base_s$s ;; E) cfg=$G/arm_ens.py; wd=results/ensmap_gate_arm_ens_s$s ;; esac
    ev=$wd/eval_trainsub_ema$IT
    if [ -f "$wd/iter_$IT.pth" ] && [ -f "$wd/ema_iter_$IT.pth" ]; then log "$a s$s 학습 이미 완료"; else
        [ -f "$STOP" ] && return 6
        run_train "$cfg" "$wd" --seed "$s" || { log "$a s$s 학습 실패"; return 1; }
        [ -f "$wd/iter_$IT.pth" ] && [ -f "$wd/ema_iter_$IT.pth" ] || { log "$a s$s: iter_$IT.pth / ema_iter_$IT.pth 없음"; return 1; }
    fi
    [ -f "$wd/iter_${IT}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $IT --config "$TE" || { log "$a s$s EMA 변환 실패"; return 1; }
    if [ ! -f "$ev/summary.json" ]; then
        [ -f "$STOP" ] && return 6
        ( export HIPAD_DAF_DETERMINISTIC=1
          $PY tools/nusc_trainsub_eval.py infer "$TE" "$wd/iter_${IT}_ema.pth" --out "$ev" --scene_stride 4 ) || { log "$a s$s 추론 실패"; return 1; }
        CUDA_VISIBLE_DEVICES="" $PY tools/nusc_trainsub_eval.py eval --out "$ev" || { log "$a s$s 평가 실패"; return 1; }
    fi
    log "$a s$s 완료: $ev/summary.json"
}
for x in E:0 E:1 B:0 B:1; do
    a=${x%%:*} s=${x##*:}
    ( run_one "$a" "$s" ) >> "$D/arm_${a}_s$s.log" 2>&1 &
    log "$a s$s 시작(PID $!, 로그 $D/arm_${a}_s$s.log)"
    sleep 180
done
wait
for x in arm_ens_s0 arm_ens_s1 arm_base_s0 arm_base_s1; do
    [ -f "results/ensmap_gate_$x/eval_trainsub_ema$IT/summary.json" ] || die "$x 결과 없음 — 판정 보류"
done
CUDA_VISIBLE_DEVICES="" $PY tools/ens_map_distill/decide_gate.py 2>&1 | tee -a "$D/decision.txt" || die "판정 실패"
log "=== 관문 끝 — $D/verdict.json ==="
