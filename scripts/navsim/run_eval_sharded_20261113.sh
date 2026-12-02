#!/bin/bash
# 수정(2026-11-13): NAVSIM 평가 추론 가속 후보(미적용; 체인 교체는 사용자 결정) — scripts/common.sh run_eval 과 같은 인자·출력
#   (<out>/results.pkl, <out>/navsim_pred.pkl, <out>/eval_*.log)을 내되, 추론을 같은 GPU 의 프로세스 EVAL_SHARDS 개로 나눈다.
#   근거: batch 1 추론이 파이썬·커널 실행 대기에 묶여 GPU 사용률 ~25 %(results/diag_navsim_eval_speed_20261113/prof_s0.txt).
#   batch 는 1 그대로(장면 안 시간 뱅크). 각 프로세스는 장면 경계에서만 자른 연속 구간을 원래 순서로 처리하고
#   (tools/navsim/shard_eval/shard_test.py), 이어 붙인 출력 목록을 tools/test.py --result_file 로 넘겨 원래 평가 경로로 저장한다.
#   검증: tools/navsim/shard_eval/compare_outputs.py 로 단일 실행과 results.pkl·navsim_pred.pkl 내용·바이트 비교.
#
#   사용(같은 꼴):
#     source scripts/common.sh; source scripts/navsim/run_eval_sharded_20261113.sh
#     HIPAD_DAF_DETERMINISTIC=1 run_eval_sharded <config> <ckpt> <out_dir> [추가 --cfg-options 항목...]
#   또는 직접: bash scripts/navsim/run_eval_sharded_20261113.sh <config> <ckpt> <out_dir> [추가 항목...]
#   환경변수: EVAL_SHARDS(기본 4), SHARD_LIMIT(검증 전용: 앞 N 표본, 장면 경계로 내림), SHARD_KEEP=1(구간 pkl 보존)
#   DataLoader worker 수를 줄이려면 추가 항목에 data.workers_per_gpu=<n> (표본 값·순서 불변 — 단일 프로세스 순차 DataLoader).

run_eval_sharded() {
    local cfg="$1" ckpt="$2" out="$3"; shift 3
    local K=${EVAL_SHARDS:-4} sd lim=() pids=() k rc=0 sha
    local ST=tools/navsim/shard_eval/shard_test.py MG=tools/navsim/shard_eval/merge_shards.py
    [ -f "$cfg" ] || die "config 없음: $cfg"
    [ -f "$ckpt" ] || die "체크포인트 없음: $ckpt"
    [ "$K" -ge 1 ] || die "EVAL_SHARDS=$K"
    [ -n "${SHARD_LIMIT:-}" ] && lim=(--limit-samples "$SHARD_LIMIT")
    # 수정(2026-11-13, 검토 A): 단일 실행과 같은 출력은 결정적 커널 + cudnn_benchmark=False 에서만 성립 → 둘 다 없으면 멈춘다
    [ "${HIPAD_DAF_DETERMINISTIC:-}" = 1 ] || die "HIPAD_DAF_DETERMINISTIC=1 이 아니다 — 구간 실행 결과가 단일 실행과 같다는 보장이 없다"
    case " $* " in *" cudnn_benchmark=False "*) ;; *) die "추가 항목에 cudnn_benchmark=False 가 없다 — 구간 실행 결과가 단일 실행과 같다는 보장이 없다" ;; esac
    mkdir -p "$out"
    exec 9>"$out/.eval.lock"
    flock -n 9 || die "$out 에 대한 평가가 이미 실행 중이다(출력 파손 방지)."
    sd="$out/shards"; mkdir -p "$sd"
    rm -f "$sd"/meta_*.json "$sd"/outputs_*.pkl "$sd"/merged_outputs.pkl
    log "EVAL(구간 $K) cfg=$cfg ckpt=$ckpt out=$out extra_opts=[$*] limit=${SHARD_LIMIT:-없음} DAF_DET=${HIPAD_DAF_DETERMINISTIC:-unset}"
    # 수정(2026-11-13, 검토 A 재확인): trap 을 구간을 띄우기 전에 건다(띄우는 도중 신호에도 고아가 남지 않게), 호출한 체인의 trap 은 끝나면 되돌린다
    local old_trap; old_trap=$(trap -p INT TERM)
    trap 'kill "${pids[@]}" 2>/dev/null' INT TERM
    for ((k = 0; k < K; k++)); do
        $PY $ST --num-shards "$K" --shard-index "$k" --meta-out "$sd/meta_$k.json" "${lim[@]}" -- \
            "$cfg" "$ckpt" --out "$sd/outputs_$k.pkl" \
            --cfg-options evaluation.jsonfile_prefix="$out" "$@" > "$sd/shard_$k.log" 2>&1 &
        pids+=($!)
    done
    # 수정(2026-11-13, 검토 A): 실행기가 죽거나 한 구간이 실패하면 남은 구간을 PID 로 바로 끝낸다(고아 프로세스가 GPU·잠금을 쥐지 않게)
    for ((k = 0; k < K; k++)); do
        wait -n "${pids[@]}" 2>/dev/null || { rc=$?; log "구간 추론 실패 rc=$rc — 남은 구간 종료 ($sd/shard_*.log)"; kill "${pids[@]}" 2>/dev/null; wait "${pids[@]}" 2>/dev/null || true; break; }
    done
    trap - INT TERM; [ -n "$old_trap" ] && eval "$old_trap"
    [ $rc -eq 0 ] || { exec 9>&-; die "$out 구간 추론 실패"; }
    sha=$($PY $MG --shard-dir "$sd" --num-shards "$K" --out "$sd/merged_outputs.pkl" 2> "$sd/merge.log" | tail -1) || { exec 9>&-; die "구간 병합 실패($sd/merge.log)"; }
    [ ${#sha} -eq 64 ] || { exec 9>&-; die "병합 sha 이상: $sha"; }
    # 평가: tools/test.py 와 같은 경로(--result_file → mmcv.dump(results.pkl) → dataset.evaluate → navsim_pred.pkl)
    $PY $ST --num-shards 1 --expect-tokens-sha "$sha" --meta-out "$sd/meta_eval.json" "${lim[@]}" -- \
        "$cfg" "$ckpt" --eval bbox --out "$out/results.pkl" --result_file "$sd/merged_outputs.pkl" \
        --cfg-options evaluation.jsonfile_prefix="$out" "$@" 2>&1 | tee "$out/eval_$(date +%m%d_%H%M).log"
    rc=${PIPESTATUS[0]}
    if [ $rc -eq 0 ] && [ "${SHARD_KEEP:-0}" != 1 ]; then
        rm -f "$sd"/outputs_*.pkl "$sd"/merged_outputs.pkl   # 같은 내용이 results.pkl 에 있다(로그·meta 는 남김)
    fi
    log "EVAL(구간 $K) 종료 rc=$rc (결과: $out/)"
    exec 9>&-
    return $rc
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    [ $# -ge 3 ] || { echo "사용: $0 <config> <ckpt> <out_dir> [추가 --cfg-options 항목...]"; exit 2; }
    source "$(cd "$(dirname "$0")/.." && pwd)/common.sh"
    check_gpu
    run_eval_sharded "$@"
fi
