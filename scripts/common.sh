#!/bin/bash
# 수정(2026-10-15): 데이터셋·단계별 학습/추론 스크립트의 공용 도우미(source 해서 쓴다).
#   종전 tools/run_nusc_laq_s1eval_s2par.sh(재시도·재개 루프), tools/eval_nusc_stage.sh(평가 잠금·로그),
#   tools/run_b2d_laq_stage12.sh(run_stage) 의 공통 부분을 한 곳에 모았다. 레시피·출력 경로 규약은 같다:
#     학습 출력  results/<run>        (run = hipad_<nusc|b2d|navsim>_laq_stage<N>[_nodiff])
#     평가 출력  evaluation/<run>     (B2D 개방루프는 evaluation/<run>_openloop)
#   규칙: GPU1 전용(2026-10-15 사용자 지시 — GPU0 사용 금지), fp32 전용(config fp16=None), 실패를 조용히 넘기지 않는다.
set -u
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
# 수정(2026-10-15): numpy 번들 OpenBLAS 0.3.20 이 이 CPU(Xeon Gold 5416S)를 Cooperlake 로 잡아 (4,4)@(4,N) float64 행렬곱을
#   틀리게 계산(N=1000 에서 오차 13.5, results/diag_blas). SkylakeX 커널로 고정하면 정확. 학습 파이프라인 출력은 두 설정에서
#   40 표본·23 항목 모두 동일함을 확인(results/diag_blas/pipe_dump.py) → 결과 불변, numpy 연산 안전성만 확보.
export OPENBLAS_CORETYPE=${OPENBLAS_CORETYPE:-SkylakeX}
# 수정(2026-11-12): CPU 과다 사용 근본 원인 — 이 값이 없으면 torch(libgomp)·OpenBLAS 가 호스트 물리 코어 64 개로 스레드 풀을 만들고
#   (컨테이너 cgroup 한도 60 코어 무시) 짧은 CPU 병렬 구간 사이에 63 스레드가 회전 대기해 학습 하나가 약 8 코어를 낭비했다
#   (nuScenes 절제 2단계 PID 3377338: 1015 % CPU, cgroup 스로틀 → B2D·NAVSIM 학습 느려짐; 진단 results/diag_omp_threads_20261112/).
#   B2D·NAVSIM 체인은 스크립트에서 따로 8 을 넣어 왔다 → 같은 값을 기본으로. 이미 정한 값(예: GRPO 채점 1)은 그대로 둔다.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-$OMP_NUM_THREADS}
# 수정(2026-11-12): OpenBLAS(numpy) 는 OPENBLAS_NUM_THREADS 가 없으면 OMP_NUM_THREADS 를 따라 DataLoader worker 마다 8 개 스레드가 대기 회전한다.
#   numpy 연산은 worker 안 작은 행렬뿐이라 1 개로 고정. 학습 입력은 1·8·미설정에서 비트 동일(nuScenes 40 표본 1,160 항목, B2D 40 표본 1,480 항목,
#   results/diag_omp_threads_20261112/pipe_hash.py).
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
PY=${PY:-/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python}
MAX_RETRY=${MAX_RETRY:-20}

log() { echo "[$(date)] $*"; }
die() { log "[중단] $*"; exit 1; }

# GPU 규칙: GPU0 금지(2026-10-15). 단일 GPU(1)만 쓴다.
check_gpu() {
    case ",$CUDA_VISIBLE_DEVICES," in
        # 수정(2026-10-26): 클라우드 이전 — GPU0 금지는 이 서버(공유 GPU0) 규칙. 클라우드에서는 HIPAD_ALLOW_GPU0=1 로 연다(기본은 종전대로 금지).
        *,0,*) [ "${HIPAD_ALLOW_GPU0:-0}" = 1 ] || die "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES — GPU0 사용 금지(사용자 규칙). GPU1 만 쓴다." ;;
    esac
    [ -n "$CUDA_VISIBLE_DEVICES" ] || die "CUDA_VISIBLE_DEVICES 가 비어 있다."
    local need=${1:-0}
    if [ "$need" -gt 0 ] && command -v nvidia-smi > /dev/null; then
        local free
        free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
        [ -n "$free" ] || die "nvidia-smi 로 GPU$CUDA_VISIBLE_DEVICES 여유 메모리를 읽지 못했다."
        log "GPU$CUDA_VISIBLE_DEVICES 여유 VRAM ${free} MiB (필요 ${need} GiB)"
        [ "$free" -ge $((need * 1024)) ] || die "GPU$CUDA_VISIBLE_DEVICES 여유 VRAM 부족(${free} MiB < ${need} GiB). MIN_FREE_GB 로 조정 가능."
    fi
}

# 수정(2026-10-26): 게이트 진단·배율 선택 스크립트가 wait_gpu 를 정의 없이 불러 VRAM 대기 없이 바로 평가로 넘어갔다 → 공용으로 둔다
#   (각 스크립트의 같은 정의는 그대로 덮어써도 동작 동일).
wait_gpu() {
    local need=$1 what=$2 free
    while : ; do
        free=$(( $(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
        [ "$free" -ge "$need" ] && { log "$what: GPU$CUDA_VISIBLE_DEVICES 여유 ${free} GiB ≥ ${need} GiB → 시작"; return 0; }
        log "$what: GPU$CUDA_VISIBLE_DEVICES 여유 ${free} GiB < ${need} GiB → 10분 뒤 다시 확인"; sleep 600
    done
}

# fp32 전용(메모리 feedback_fp32_only): config 의 fp16 이 None 이어야 한다.
# 수정(2026-10-18): 사용자 결정 — fp16(HiP-AD 원본, 정적 배율)도 허용. 동적 배율(넘친 step 건너뛰기)은 금지라 막는다.
check_fp32() {
    $PY - "$1" <<'PYEOF' || die "$1: 허용되지 않는 정밀도 설정(fp32 또는 정적 float loss_scale 의 fp16 만 허용)."
import sys
from mmcv import Config
c = Config.fromfile(sys.argv[1])
f = c.get("fp16")
ok = f is None or (isinstance(f.get("loss_scale"), (int, float)) and set(f.keys()) <= {"loss_scale"})
sys.exit(0 if ok else 1)
PYEOF
}

# 학습: 같은 work-dir 의 latest.pth 가 있으면 재개, 비정상 종료 시 MAX_RETRY 번까지 재개(종전 드라이버와 같은 루프).
#   사용: run_train <config> <work_dir> [--cfg-options ...]
run_train() {
    local cfg="$1" wd="$2"; shift 2
    local extra=("$@") try=0 rc
    [ -f "$cfg" ] || die "config 없음: $cfg"
    check_fp32 "$cfg"
    while : ; do
        local args=(--no-validate --work-dir "$wd" --seed 0)
        [ -f "$wd/latest.pth" ] && args+=(--resume-from "$wd/latest.pth")
        [ ${#extra[@]} -gt 0 ] && args+=("${extra[@]}")
        log "TRAIN $cfg → $wd (try $try/$MAX_RETRY, resume=$([ -f "$wd/latest.pth" ] && readlink "$wd/latest.pth" || echo none))"
        # 수정(2026-10-15): 검토 버그 — 호출 측 set -e 에서 실패 시 셸이 바로 끝나 재개 루프가 죽어 있었다. && / || 로 rc 를 받는다.
        # 수정(2026-10-20): 무결점 규칙 결함 수정 — 엄격 fp16 정지 메시지는 학습 프로그램의 화면 출력(stdout/stderr)에만 남는데
        #   아래 검사가 작업 폴더 *.log 만 보아 NaN 정지를 놓치고 같은 체크포인트에서 7회 재시작했다(10-20 14:55~16:55).
        #   화면 출력을 시도마다 파일로도 남기고(tee) 그 파일을 검사한다. rc 는 PIPESTATUS 로 학습 프로그램 것을 받는다.
        local tlog="$wd/train_stdout_try$try.log"; mkdir -p "$wd"
        $PY tools/train.py "$cfg" "${args[@]}" 2>&1 | tee "$tlog"; rc=${PIPESTATUS[0]}
        [ $rc -eq 0 ] && { log "TRAIN DONE $wd"; return 0; }
        # 수정(2026-10-19): 무결점 검사 1차 지적 3·11 — 수치 문제(fp16 넘침 정지·NaN/Inf·비유한 캐시)로 멈춘 경우는 재개하면 다른 순서로
        #   그 지점을 지나쳐 문제를 덮게 된다(건너뛰기 금지 원칙). 마지막 학습 로그에서 이런 표시가 보이면 재시도하지 않고 멈춘다.
        #   재시도는 NAS 지연·프로세스 종료 같은 비수치 장애에만 한다.
        local lastlog; lastlog=$(ls -t "$wd"/*.log 2>/dev/null | grep -v train_stdout | head -1)
        if tail -n 400 "$tlog" ${lastlog:+"$lastlog"} 2>/dev/null | grep -qiE "FloatingPointError|fp16 strict|non-finite|nan or inf|비유한|is not finite|유한하지 않|동결 검사 실패|FreezeParamsHook:"; then  # 수정(2026-11-10): 검토 — 동결 검사 실패도 재시도 없이 정지
            log "$cfg 수치 문제로 정지(rc=$rc, 로그 $tlog) → 재개하지 않음. 원인 수정 후 수동 재시작."; return $rc
        fi
        try=$((try + 1))
        [ $try -gt "$MAX_RETRY" ] && { log "$cfg 재시도 초과 rc=$rc"; return $rc; }
        log "$cfg 비정상 종료 rc=$rc → 30초 후 재개 ($try/$MAX_RETRY)"; sleep 30
    done
}

# 추론+평가: tools/test.py --eval bbox, 결과 pkl·json·로그를 <out_dir> 에 남긴다. 같은 출력에 대한 동시 실행은 잠금으로 막는다
#   (동시 쓰기로 results_nusc.json 이 깨진 2026-08-11 사례).
#   사용: run_eval <config> <ckpt> <out_dir> [추가 --cfg-options 항목...]
run_eval() {
    local cfg="$1" ckpt="$2" out="$3"; shift 3
    [ -f "$cfg" ] || die "config 없음: $cfg"
    [ -f "$ckpt" ] || die "체크포인트 없음: $ckpt"
    mkdir -p "$out"
    exec 9>"$out/.eval.lock"
    flock -n 9 || die "$out 에 대한 평가가 이미 실행 중이다(출력 파손 방지)."
    log "EVAL cfg=$cfg ckpt=$ckpt out=$out extra_opts=[$*]"
    $PY tools/test.py "$cfg" "$ckpt" --eval bbox --out "$out/results.pkl" \
        --cfg-options evaluation.jsonfile_prefix="$out" "$@" 2>&1 | tee "$out/eval_$(date +%m%d_%H%M).log"
    local rc=${PIPESTATUS[0]}
    log "EVAL 종료 rc=$rc (결과: $out/)"
    exec 9>&-
    return $rc
}
