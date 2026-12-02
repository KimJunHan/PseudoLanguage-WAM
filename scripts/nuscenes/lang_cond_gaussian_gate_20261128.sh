#!/bin/bash
# 수정(2026-11-28): 사용자 결정(11-28) "언어 조건 Gaussian" 사후 탐침 관문 — 새 파일. 설계·사전 등록 docs/lang_cond_gaussian_20261128.md §0.
#   **사용자 승인 뒤에만 실행.** (1) GPU: 이전 최종 MCMC SFT 시드 0/1/2 EMA 로 train 부분집합(stride 4) 기록(dump_query_feats.py, 시드당 ≈25 분, 순차)
#   (2) CPU: 시드별 관문(probe_gate.py run, 3 프로세스 × 2 스레드, nice 10) → 판정(verdict).
# 사용: setsid nohup bash scripts/nuscenes/lang_cond_gaussian_gate_20261128.sh <승인된 GPU 번호> \
#         > results/lang_cond_gaussian_20261128/chain.log 2>&1 < /dev/null &
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
G=${1:?승인된 GPU 번호}
[[ "$G" =~ ^[0-3]$ ]] || die "GPU 번호 이상: $G"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G LCG_ALLOW_GPU=$G HIPAD_DAF_DETERMINISTIC=1
[ "$G" = 0 ] && export HIPAD_ALLOW_GPU0=1
NEED_GB=${NEED_GB:-30}
TEST=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
OUT=results/lang_cond_gaussian_20261128
R=results
mkdir -p "$OUT"
check_gpu 0
for s in 0 1 2; do
    ck=$R/hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s$s/iter_7032_ema.pth
    ref=$R/eval_prevfinal_m${s}_ema_det_sel/splat_rescore_trainsel/dump.pt
    for f in "$ck" "$ref"; do [ -f "$f" ] || die "없음: $f"; done
    d=$OUT/dump_m$s
    if [ ! -f "$d/dump.pt" ]; then
        wait_gpu "$NEED_GB" "언어 조건 Gaussian 기록 시드 $s"
        log "기록 시작 시드 $s → $d"
        $PY tools/lang_cond_gaussian/dump_query_feats.py "$TEST" "$ck" --out "$d" --scene_stride 4 --ref_dump "$ref" \
            --cfg-options "$BOX" 2>&1 | tee -a "$OUT/dump_m$s.log" || die "기록 실패 시드 $s"
    fi
done
log "GPU 단계 끝 — CPU 관문 시작"
PIDS=()
for s in 0 1 2; do
    CUDA_VISIBLE_DEVICES="" SELECT_THREADS=2 OMP_NUM_THREADS=2 nice -n 10 $PY tools/lang_cond_gaussian/probe_gate.py run \
        --dump "$OUT/dump_m$s/dump.pt" --out "$OUT/probe_seed$s.json" > "$OUT/probe_seed$s.log" 2>&1 &
    PIDS+=($!)
done
for p in "${PIDS[@]}"; do wait "$p" || die "관문 실패(로그 $OUT/probe_seed*.log)"; done
CUDA_VISIBLE_DEVICES="" $PY tools/lang_cond_gaussian/probe_gate.py verdict --jsons $OUT/probe_seed{0,1,2}.json --out $OUT/verdict.json
log "완료: $OUT/verdict.json"
