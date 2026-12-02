#!/bin/bash
# 수정(2026-11-26): 사용자 결정 "학생 재학습도 캐시 끝나면 바로 시작하자" + "GPU VRAM 을 최대로 사용해서 … 시간을 단축" — 새 파일.
#   새 교사 캐시(data/nuscenes/laq_cache_wm = 기존 7 폴더 링크 + wm_objects)로 LaQ-AD nuScenes 최종 레시피 전체를 다시 학습한다.
#   레시피는 기준과 같다(configs/nuscenes/wmv2/* — 차이는 tools/verify_v2/check_wmv2_configs.py 가 병합 config 로 검사):
#     0) 대기: wm_objects/_VERIFIED.json 의 PASS=true 그리고 launch_rule_pass=true (사전 등록한 병합 교사 시작 규칙 통과)
#     1) CPU 검사(config 대조·로더·캐시 링크·_meta·색인 표본 수) → GPU 마스크 검사(test_wm_mask_attn_gpu.py)
#     2) 2-iter 스모크: 1단계(고른 GPU 수 판, optimizer step 2) + 2단계(쓸 수 있는 GPU 수 판들, step 2) — 손실 유한·체크포인트·EMA 저장
#     3) 1단계(GPU N1 ∈ {4,2,1}, 누적 4/N1) → EMA 변환 → results/hipad_nusc_laq_wmv2_stage1_final_ema.pth 링크
#     4) 2단계(GPU N2 ∈ {3,2,1}, 누적 6/N2) → EMA 변환 → results/hipad_nusc_laq_wmv2_stage2_final_ema.pth 링크
#     5) MCMC 정답: 2단계 EMA 로 train 덤프 → gen_mcmc_targets.py(기준 v2.3 과 같은 인자)
#     6) MCMC SFT 시드 0·1·2 — 시드마다 GPU 1장(기준 1 GPU 배치 그대로), 빈 GPU 수만큼 나란히
#     7) 시드마다: train(scene_stride 4) splat rescore 선택(결정적 커널) → 그 설정으로 val 결정적 평가 1회 + 계획 평가
#        val 은 시드마다 이 한 번만 쓴다(results/wmv2_student_chain_20261126/val_use.jsonl 에 기록). 중간 단계 val 평가는 하지 않는다.
#     8) 3 시드 평균·표준편차 요약
#   GPU 규칙: "빈 GPU" = 남의 계산 프로세스가 20 GB 넘게 쓰지 않는 GPU. 우선 GPU0·GPU3. GPU1·GPU2 는 여유 ≥ 60 GB 이고 우리 작업을
#     올린 뒤에도 ≥ 15 GB 남을 때만. 실행 중 우리가 쓰는 GPU1/2 의 여유가 15 GB 아래로 떨어지면 우리 작업을 멈추고(저장 지점에서 재개) 기다린다.
#   보호: B2D 로그에 새 VK_ERROR_DEVICE_LOST 가 생기거나 STOP 파일이 생기면 우리 작업을 모두 끝내고 멈춘다(재실행하면 이어서).
#   실패하면 멈춘다 — 수치 문제(NaN/Inf·비유한)는 재시도하지 않는다. 건너뛰기·무시 없음.
#   사용(실행은 사용자/조정자 확인 뒤):
#     setsid nohup bash scripts/nuscenes/chain_wm_student_20261126.sh > results/wmv2_student_chain_20261126.out 2>&1 < /dev/null &
#   환경 변수: CHAIN_DRYRUN=1(CPU 검사만), MIN_N1(1단계 최소 GPU 수, 기본 2 — 그보다 적으면 기다린다), SEEDS(기본 "0 1 2"),
#     MAX_RETRY(비수치 장애 재개 횟수, 기본 2), STOP 파일 = results/wmv2_student_chain_20261126/STOP
set -u
set -o pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh > /dev/null 2>&1 || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=. OPENBLAS_CORETYPE=SkylakeX PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
PYB=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin
PY=$PYB/python
R=results/wmv2_student_chain_20261126
LOG=$R/chain.log
STOP=$R/STOP
mkdir -p "$R" "$R/claims"
CACHE=data/nuscenes/laq_cache_wm
VER=$CACHE/wm_objects/_VERIFIED.json
W=configs/nuscenes/wmv2
TEST=$W/stage2/test.py
S1P=hipad_nusc_laq_wmv2_stage1_e3_nuim_ddp     # + N1
S2P=hipad_nusc_laq_wmv2_stage2_e3_nuim_ddp     # + N2
S3=hipad_nusc_laq_wmv2_stage3_sft_mcmc
FIN1=results/hipad_nusc_laq_wmv2_stage1_final_ema.pth
FIN2=results/hipad_nusc_laq_wmv2_stage2_final_ema.pth
TGT=results/mcmc_sft/wmv2_e3_nuim_v23
SEEDS=${SEEDS:-"0 1 2"}
MIN_N1=${MIN_N1:-2}
MAX_RETRY=${MAX_RETRY:-2}
BOX="model.head.onedecoder_head.plan_decoder.rescore_mode=box"
FOLDLOGS="results/b2d_closedloop_220_20261124 evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"   # 폴더 전체(*.log) — 폴드 B 새 로그도 잡는다
NUMPAT="FloatingPointError|fp16 strict|non-finite|nan or inf|비유한|is not finite|유한하지 않|EMA 파일이 없다|EMA\] .*맞지 않다|EMA\] .*설정이 지금과 다르다"
NEED1=40; NEED2=30; NEED3=30; NEEDE=30    # GB: 1단계 실측 31.5, 2단계 19.5, 평가·덤프 여유 포함

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { log "[중단] $*"; kill_active; exit 1; }
exec 7>"$R/.chain.lock"; flock -n 7 || { echo "이미 실행 중($R/.chain.lock)"; exit 1; }

# ---------------------------------------------------------------- 실행 중 작업·보호
ACTIVE=()          # 우리가 띄운 프로세스 그룹(setsid → pid = pgid)
declare -A PIDGPU  # pid → 쓰는 GPU 목록(쉼표)
kill_active() {
    local p
    for p in "${ACTIVE[@]:-}"; do [ -n "$p" ] && kill -TERM -- -"$p" 2>/dev/null; done
    sleep 20
    for p in "${ACTIVE[@]:-}"; do [ -n "$p" ] && kill -KILL -- -"$p" 2>/dev/null; done
    ACTIVE=(); return 0
}
devlost() { grep -rho --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS 2>/dev/null | wc -l; }
DL0=$(devlost)
gpu_free_mib() { nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }
# guard: 0 = 정상, 3 = STOP, 4 = DEVICE_LOST, 75 = GPU1/2 여유 부족(우리 작업을 멈추고 기다린 뒤 재개)
guard() {
    [ -f "$STOP" ] && { log "STOP 파일 → 우리 작업 정리 후 중지"; return 3; }
    local n; n=$(devlost)
    [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 우리 작업 정리 후 중지"; return 4; }
    local p g f
    for p in "${ACTIVE[@]:-}"; do
        [ -n "$p" ] || continue
        for g in ${PIDGPU[$p]//,/ }; do
            case $g in 1|2) f=$(gpu_free_mib "$g"); [ "$f" -lt $((15 * 1024)) ] && { log "GPU$g 여유 ${f} MiB < 15 GB(B2D 보호) → 우리 작업 멈춤"; return 75; } ;; esac
        done
    done
    return 0
}
# watch <pid...>: 모두 끝날 때까지 60초마다 guard. 반환 = 첫 실패 rc(guard 75 면 75). STOP/DEVICE_LOST 는 정리 후 종료.
watch() {
    local rc=0 p g alive
    while :; do
        alive=0
        for p in "$@"; do kill -0 "$p" 2>/dev/null && alive=1; done
        [ $alive = 0 ] && break
        sleep 60
        guard; g=$?
        case $g in
            0) ;;
            75) kill_active; return 75 ;;
            *) kill_active; log "[중단] 보호 장치 rc=$g"; exit $g ;;
        esac
    done
    for p in "$@"; do wait "$p"; local r=$?; [ $r -ne 0 ] && [ $rc -eq 0 ] && rc=$r; done
    local keep=(); for p in "${ACTIVE[@]:-}"; do case " $* " in *" $p "*) ;; *) [ -n "$p" ] && keep+=("$p") ;; esac; done
    ACTIVE=("${keep[@]:-}")
    return $rc
}
# bg <gpus> <logfile> <명령...>: 새 세션으로 띄우고 pid 를 BGPID 에 둔다(잠금 fd 7 은 넘기지 않음)
bg() {
    local gpus=$1 lf=$2; shift 2
    CUDA_VISIBLE_DEVICES=$gpus setsid "$@" > "$lf" 2>&1 < /dev/null 7>&- &
    BGPID=$!; ACTIVE+=("$BGPID"); PIDGPU[$BGPID]=$gpus
    local g; for g in ${gpus//,/ }; do echo "$BGPID" > "$R/claims/gpu$g.$BGPID"; done   # 시드 하위 셸끼리 같은 GPU 를 고르지 않게
}

# ---------------------------------------------------------------- GPU 고르기
# 남의 계산 프로세스 중 20 GB 넘는 것이 있는가(우리 프로세스 제외)
foreign_big() {
    local g=$1 uuid ours p
    uuid=$(nvidia-smi -i "$g" --query-gpu=uuid --format=csv,noheader) || die "nvidia-smi 실패"
    ours=" $(for p in "${ACTIVE[@]:-}"; do [ -n "$p" ] && pgrep -g "$p" 2>/dev/null; done | tr '\n' ' ') "
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits | \
        awk -F', ' -v u="$uuid" -v ours="$ours" '$1==u && $3>20480 && index(ours, " "$2" ")==0 {f=1} END{exit f?0:1}'
}
eligible() {   # eligible <gpu> <필요 GB>
    local g=$1 need=$2 f; f=$(gpu_free_mib "$g") || return 1
    case $g in
        0|3) foreign_big "$g" && return 1; [ "$f" -ge $(((need + 2) * 1024)) ] ;;
        1|2) [ "$f" -ge $((60 * 1024)) ] && [ $((f - need * 1024)) -ge $((15 * 1024)) ] ;;
        *) return 1 ;;
    esac
}
in_use() {   # 이 체인(하위 셸 포함)이 이미 잡은 GPU 인가 — 표식 파일 + 살아 있는 pid 로 판정(죽은 표식은 지움)
    local f p; for f in "$R"/claims/gpu"$1".*; do [ -f "$f" ] || continue; p=${f##*.}
        kill -0 "$p" 2>/dev/null && return 0; rm -f "$f"; done; return 1; }
free_list() {  # free_list <필요 GB> → 빈 GPU 번호(우선순위 0 3 1 2)
    local g out=(); for g in 0 3 1 2; do in_use "$g" && continue; eligible "$g" "$1" && out+=("$g"); done; echo "${out[@]:-}"
}
wait_gpus() {  # wait_gpus <개수> <필요 GB> → GPUS="a,b"
    local k=$1 need=$2 l
    while :; do
        guard; case $? in 0|75) ;; *) exit 3 ;; esac
        read -r -a l <<< "$(free_list "$need")"
        [ ${#l[@]} -ge "$k" ] && { GPUS=$(IFS=,; echo "${l[*]:0:$k}"); return 0; }
        log "빈 GPU ${#l[@]}장(${l[*]:-없음}) < 필요 $k장 → 10분 뒤 다시 확인"; sleep 600
    done
}

# ---------------------------------------------------------------- 학습·평가 도구
resume_ckpt() {   # 읽히는 latest.pth, 아니면 EMA 짝이 있는 가장 새 iter_N.pth
    local wd=$1 c n
    for c in "$wd/latest.pth" $(ls -t "$wd"/iter_*.pth 2>/dev/null | grep -v _ema); do
        [ -f "$c" ] || continue
        n=$(basename "$(readlink -f "$c")" .pth); n=${n#iter_}
        [ -f "$wd/ema_iter_$n.pth" ] || continue
        $PY -c "import torch,sys; torch.load(sys.argv[1], map_location='cpu', weights_only=False)" "$c" 2>/dev/null && { echo "$c"; return 0; }
        log "재개 후보 $c 를 읽지 못함 — 이전 체크포인트 확인" >&2
    done
    return 0
}
# train <cfg> <wd> <N> <GB> <port> <max_iter> [추가 인자...]: 재개·재시도·보호 포함. N 은 이 작업 폴더에 고정(.ndev)
train() {
    local cfg=$1 wd=$2 n=$3 need=$4 port=$5 mx=$6; shift 6
    local extra=("$@") try=0 rc rs tlog
    mkdir -p "$wd"
    if [ -f "$wd/.ndev" ]; then [ "$(cat "$wd/.ndev")" = "$n" ] || die "$wd 는 GPU $(cat "$wd/.ndev")장으로 시작됨 — $n 장으로 재개 불가"; else echo "$n" > "$wd/.ndev"; fi
    while :; do
        [ -f "$wd/iter_$mx.pth" ] && [ -f "$wd/ema_iter_$mx.pth" ] && { log "학습 완료 $wd"; return 0; }
        wait_gpus "$n" "$need"
        local args=(--no-validate --work-dir "$wd" --seed 0)
        rs=$(resume_ckpt "$wd"); [ -n "$rs" ] && args+=(--resume-from "$rs")
        [ ${#extra[@]} -gt 0 ] && args+=("${extra[@]}")
        tlog="$wd/train_stdout_$(date +%m%d_%H%M)_try$try.log"
        log "TRAIN $cfg → $wd GPU[$GPUS] (N=$n, 재개=${rs:-없음}, 시도 $try/$MAX_RETRY)"
        if [ "$n" = 1 ]; then
            bg "$GPUS" "$tlog" $PY tools/train.py "$cfg" "${args[@]}"
        else
            bg "$GPUS" "$tlog" $PYB/torchrun --nproc_per_node="$n" --master_port="$port" tools/train.py "$cfg" --launcher pytorch "${args[@]}"
        fi
        watch "$BGPID"; rc=$?
        if [ $rc = 75 ]; then log "B2D 보호로 멈춤 → 10분 뒤 저장 지점에서 재개"; sleep 600; continue; fi
        [ $rc -eq 0 ] && [ -f "$wd/iter_$mx.pth" ] && [ -f "$wd/ema_iter_$mx.pth" ] && { log "학습 완료 $wd"; return 0; }
        tail -n 400 "$tlog" | grep -qiE "$NUMPAT" && die "수치 문제 또는 EMA 재개 오류(rc=$rc, $tlog) — 재개하지 않음. 원인 수정 후 수동 재시작"
        try=$((try + 1)); [ $try -gt "$MAX_RETRY" ] && die "재시도 초과 rc=$rc ($tlog)"
        log "비정상 종료 rc=$rc ($tlog) → 60초 뒤 저장 지점에서 재개 ($try/$MAX_RETRY)"; sleep 60
    done
}
ema_convert() {  # ema_convert <wd> <iter> <cfg>
    [ -f "$1/iter_$2_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$1" "$2" --config "$3" >> "$LOG" 2>&1 || die "EMA 변환 실패: $1 $2"
}
link_final() {   # link_final <링크> <wd> <iter>: 이미 있으면 같은 대상인지 확인
    local tgt; tgt="$(basename "$2")/iter_$3_ema.pth"
    [ -f "$2/iter_$3_ema.pth" ] || die "없음: $2/iter_$3_ema.pth"
    if [ -L "$1" ]; then [ "$(readlink "$1")" = "$tgt" ] || die "$1 → $(readlink "$1") (기대 $tgt) — 다른 판이 이미 연결됨, 수동 확인"
    else ln -s "$tgt" "$1" || die "링크 실패 $1"; fi
    log "링크 $1 → $tgt"
}
det_check() {   # 결정적 커널이 실제로 실리는지(평가 프로세스와 같은 환경)
    HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=$1 $PY - <<'PYEOF' >> "$LOG" 2>&1 || die "HIPAD_DAF_DETERMINISTIC=1 확인 실패"
import os, sys
sys.path.insert(0, ".")
from mmdet3d_plugin.ops import deformable_aggregation as D
assert os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
D._daf_det_forward()
assert any("daf_det" in m for m in sys.modules), "daf_det 확장이 import 되지 않았다"
print("[OK] HIPAD_DAF_DETERMINISTIC=1")
PYEOF
}

# ---------------------------------------------------------------- 0) 캐시 확인 대기
log "=== wmv2 학생 재학습 체인 시작 (DEVICE_LOST 기준 $DL0) ==="
cpu_checks() {
    CUDA_VISIBLE_DEVICES="" $PY tools/verify_v2/check_wmv2_configs.py >> "$LOG" 2>&1 || die "config 대조 실패(tools/verify_v2/check_wmv2_configs.py)"
    CUDA_VISIBLE_DEVICES="" $PY tools/verify_v2/test_wm_objects_loader_cpu.py >> "$LOG" 2>&1 || die "로더 CPU 검사 실패"
    for f in tools/train.py tools/test.py tools/ema_to_ckpt.py tools/plan_scorer/dump_plan_feats.py tools/mcmc_sft/gen_mcmc_targets.py \
             tools/select_splat_rescore.py tools/eval_nusc_planning.py tools/verify_v2/test_wm_mask_attn_gpu.py \
             ckpts/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth \
             mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
        [ -f "$f" ] || die "없음: $f"
    done
    log "CPU 검사(config 대조·로더) 통과"
}
cpu_checks
[ "${CHAIN_DRYRUN:-0}" = 1 ] && { log "CHAIN_DRYRUN=1 — CPU 검사만 하고 종료"; exit 0; }
while :; do
    guard; case $? in 0|75) ;; *) exit 3 ;; esac
    if [ -f "$VER" ]; then
        st=$($PY -c "import json,sys; d=json.load(open(sys.argv[1])); print('GO' if d.get('PASS') is True and d.get('launch_rule_pass') is True else ('NOGO' if 'launch_rule_pass' in d else 'WAIT'))" "$VER") \
            || die "$VER 읽기 실패"
        [ "$st" = GO ] && break
        [ "$st" = NOGO ] && die "$VER: PASS/launch_rule_pass 가 true 가 아니다 — 시작 규칙 불통과, 학생 재학습 시작 안 함"
    fi
    log "$VER (PASS·launch_rule_pass) 대기 → 10분 뒤 다시 확인"; sleep 600
done
log "캐시 확인 통과: $(tr -d '\n' < "$VER" | cut -c1-300)"
# 캐시 구조·표본 수 검사(CPU)
CUDA_VISIBLE_DEVICES="" $PY - "$CACHE" "$W/stage1/train_ddp4.py" >> "$LOG" 2>&1 <<'PYEOF' || die "캐시 구조 검사 실패"
import json, os, pickle, random, sys
import torch
from mmcv import Config
root, cfgp = sys.argv[1:]
for f in ["context", "detection", "tracking", "motion", "map", "plan", "action", "_index"]:
    p = os.path.join(root, f)
    assert os.path.islink(p) and os.readlink(p).rstrip("/") == f"../laq_cache/{f}", (p, os.path.islink(p) and os.readlink(p))
wd = os.path.join(root, "wm_objects")
meta = json.load(open(os.path.join(wd, "_meta.json")))
L = int(meta["L"])
assert L > 0 and meta["hidden_dim"] == 1536 and meta["layer"] == 18 and meta["pool"] == "line_mean_l18" \
    and meta["teacher_chain_verified"] is True and meta["format"] in ("pcgv2_wm", "w_v1"), meta
idx = {}
for l in open(os.path.join(wd, "_index.jsonl")):
    if l.strip():
        r = json.loads(l); assert r["token"] not in idx, r["token"]; idx[r["token"]] = r
c = Config.fromfile(cfgp)
toks = set()
for ds in (c.data.train, c.data.val):
    toks |= {i["token"] for i in pickle.load(open(ds.ann_file, "rb"))["infos"]}
files = {n[:-3] for n in os.listdir(wd) if n.endswith(".pt")}
miss_i, miss_f = toks - set(idx), toks - files
assert not miss_i and not miss_f, f"색인 누락 {len(miss_i)}, 파일 누락 {len(miss_f)}"
for t in random.Random(0).sample(sorted(toks), 64):
    d = torch.load(os.path.join(wd, f"{t}.pt"), map_location="cpu", weights_only=True)
    h, m = d["hidden"], d["attn_mask"]
    assert h.shape == (L, 1536) and h.dtype == torch.bfloat16 and m.shape == (L,) and m.dtype == torch.uint8, (t, h.shape, m.shape)
    assert int(m.sum()) == idx[t]["n_objects"] and bool(torch.isfinite(h.float()).all()), t
nz = sum(1 for t in toks if idx[t]["n_objects"] == 0)
print(f"[OK] 캐시 구조: 형식 {meta['format']}, L {L}, 표본 {len(toks)}, 물체 0 개 표본 {nz}, 평균 물체 수 "
      f"{sum(idx[t]['n_objects'] for t in toks) / len(toks):.1f}, L 상한 도달 {sum(1 for t in toks if idx[t]['n_objects'] >= L)}")
PYEOF
log "캐시 구조 검사 통과($(grep '\[OK\] 캐시 구조' "$LOG" | tail -1 | cut -c1-200))"

# ---------------------------------------------------------------- 1) GPU 마스크 검사 · 2) 스모크
SM=$R/smoke
if [ ! -f "$SM/done" ]; then
    mkdir -p "$SM"
    wait_gpus 1 "$NEEDE"
    bg "$GPUS" "$SM/mask_attn_gpu.log" $PY tools/verify_v2/test_wm_mask_attn_gpu.py --n 6
    watch "$BGPID" || die "GPU 마스크 검사 실패($SM/mask_attn_gpu.log)"
    grep -q "^PASS" "$SM/mask_attn_gpu.log" || die "GPU 마스크 검사 PASS 없음"
    log "GPU 마스크 검사 통과"
fi
# N1 고르기(처음 한 번, 이후 고정): 빈 GPU 가 MIN_N1 장 이상일 때까지 기다린다
if [ -f "$R/n1" ]; then N1=$(cat "$R/n1"); else
    while :; do
        read -r -a l <<< "$(free_list "$NEED1")"
        k=${#l[@]}; [ $k -ge 4 ] && { N1=4; break; }; [ $k -ge 2 ] && [ "$MIN_N1" -le 2 ] && { N1=2; break; }
        [ $k -ge 1 ] && [ "$MIN_N1" -le 1 ] && { N1=1; break; }
        log "1단계용 빈 GPU ${k}장(${l[*]:-없음}) < MIN_N1=$MIN_N1 → 10분 뒤 다시 확인"; sleep 600
        guard; case $? in 0|75) ;; *) exit 3 ;; esac
    done
    echo "$N1" > "$R/n1"
fi
G1=$((4 / N1)); IT1=$((43900 * G1)); S1=$S1P$N1; C1=$W/stage1/train_ddp$N1.py
log "1단계 판: GPU $N1장 × batch 16 × 누적 $G1 = 64, $IT1 iter ($C1)"
smoke_train() {  # smoke_train <cfg> <wd> <N> <GB> <port> <G> [cfg-options...]
    local cfg=$1 wd=$2 n=$3 need=$4 port=$5 g=$6; shift 6
    local it=$((2 * g))
    [ -f "$wd/iter_$it.pth" ] && [ -f "$wd/ema_iter_$it.pth" ] && return 0
    rm -rf "$wd"; mkdir -p "$wd"   # 스모크 폴더만(실험 기록 아님) — 매번 처음부터
    wait_gpus "$n" "$need"
    local opts=(--cfg-options runner.max_iters=$it checkpoint_config.interval=$it log_config.interval=1 "$@")
    log "스모크 $cfg GPU[$GPUS] N=$n, $it iter(optimizer step 2)"
    if [ "$n" = 1 ]; then bg "$GPUS" "$wd/stdout.log" $PY tools/train.py "$cfg" --no-validate --work-dir "$wd" --seed 0 "${opts[@]}"
    else bg "$GPUS" "$wd/stdout.log" $PYB/torchrun --nproc_per_node="$n" --master_port="$port" tools/train.py "$cfg" --launcher pytorch \
            --no-validate --work-dir "$wd" --seed 0 "${opts[@]}"; fi
    watch "$BGPID" || die "스모크 실패: $wd/stdout.log"
    [ -f "$wd/iter_$it.pth" ] && [ -f "$wd/ema_iter_$it.pth" ] || die "스모크 체크포인트/EMA 없음: $wd"
    $PY - "$wd" "$it" >> "$LOG" 2>&1 <<'PYEOF' || die "스모크 손실 검사 실패: $wd"
import glob, json, math, sys
wd, it = sys.argv[1], int(sys.argv[2])
rows = [json.loads(l) for f in glob.glob(f"{wd}/*.log.json") for l in open(f) if '"mode": "train"' in l]
assert len(rows) >= it, (len(rows), it)
for r in rows:
    for k, v in r.items():
        if "loss" in k and isinstance(v, (int, float)):
            assert math.isfinite(v), (k, v, r["iter"])
print(f"[OK] 스모크 {wd}: train 기록 {len(rows)}, 손실 유한, 최대 메모리 {max(r.get('memory', 0) for r in rows)} MiB, loss {rows[-1].get('loss')}")
PYEOF
    log "$(grep "\[OK\] 스모크 $wd" "$LOG" | tail -1)"
}
if [ ! -f "$SM/done" ]; then
    smoke_train "$C1" "$SM/s1_ddp$N1" "$N1" "$NEED1" 29741 "$G1"
    # 2단계 판들(GPU 1·2·3장)을 지금 쓸 수 있는 만큼 미리 시험 — 1단계 스모크 가중치로 시작(구조 확인용)
    read -r -a l <<< "$(free_list "$NEED2")"; k=${#l[@]}; [ $k -gt 3 ] && k=3
    for n in $(seq 1 "$k"); do
        smoke_train "$W/stage2/train_ddp$n.py" "$SM/s2_ddp$n" "$n" "$NEED2" $((29741 + n)) $((6 / n)) load_from="$SM/s1_ddp$N1/iter_$((2 * G1)).pth"
    done
    touch "$SM/done"; log "스모크 통과(1단계 GPU $N1, 2단계 GPU 1..$k)"
fi

# ---------------------------------------------------------------- 3) 1단계
train "$C1" "results/$S1" "$N1" "$NEED1" 29751 "$IT1"
ema_convert "results/$S1" "$IT1" "$C1"
link_final "$FIN1" "results/$S1" "$IT1"

# ---------------------------------------------------------------- 4) 2단계
if [ -f "$R/n2" ]; then N2=$(cat "$R/n2"); else
    while :; do
        read -r -a l <<< "$(free_list "$NEED2")"; k=${#l[@]}
        [ $k -ge 1 ] && break
        log "2단계용 빈 GPU 없음 → 10분 뒤 다시 확인"; sleep 600
        guard; case $? in 0|75) ;; *) exit 3 ;; esac
    done
    N2=$k; [ $N2 -gt 3 ] && N2=3
    [ -f "$SM/s2_ddp$N2/iter_$((2 * 6 / N2)).pth" ] || smoke_train "$W/stage2/train_ddp$N2.py" "$SM/s2_ddp$N2" "$N2" "$NEED2" $((29741 + N2)) $((6 / N2)) load_from="$FIN1"
    echo "$N2" > "$R/n2"
fi
G2=$((6 / N2)); IT2=$((35160 * G2 / 6)); S2=$S2P$N2; C2=$W/stage2/train_ddp$N2.py
log "2단계 판: GPU $N2장 × batch 8 × 누적 $G2 = 48, $IT2 iter ($C2)"
train "$C2" "results/$S2" "$N2" "$NEED2" 29761 "$IT2"
ema_convert "results/$S2" "$IT2" "$C2"
link_final "$FIN2" "results/$S2" "$IT2"
CK2=results/$S2/iter_${IT2}_ema.pth

# ---------------------------------------------------------------- 5) MCMC 정답(기준 v2.3 과 같은 절차·인자)
DUMP=results/${S2}_ema_plan_scorer/dump_train
if [ ! -f "$TGT/targets_mcmc.npz" ]; then
    mkdir -p "$(dirname "$DUMP")" results/mcmc_sft
    wait_gpus 1 "$NEEDE"
    log "train 덤프(2단계 EMA, $TEST) GPU[$GPUS]"
    bg "$GPUS" "$(dirname "$DUMP")/dump_train.log" $PY tools/plan_scorer/dump_plan_feats.py "$TEST" "$CK2" --split train --out "$DUMP" --workers 8
    watch "$BGPID" || die "train 덤프 실패($(dirname "$DUMP")/dump_train.log)"
    INFO=$($PY -c "import json; print(json.load(open('$DUMP/manifest.json'))['ann_file'])") || die "덤프 manifest 읽기 실패"
    CUDA_VISIBLE_DEVICES="" $PY tools/mcmc_sft/gen_mcmc_targets.py --dump "$DUMP" --info "$INFO" --out "$TGT" \
        --eps 0.5 --n_steps 10 --seed 20261105 --workers 24 --proposal smooth --corr_len_s 1.0 --speed_bins 0.5,3,6,9 \
        --no_reverse_m 0.05 > results/mcmc_sft/gen_wmv2_e3_nuim_v23.log 2>&1 || die "정답 생성 실패(results/mcmc_sft/gen_wmv2_e3_nuim_v23.log)"
    [ -f "$TGT/targets_mcmc.npz" ] || die "정답 파일 없음: $TGT/targets_mcmc.npz"
fi
log "MCMC 정답: $TGT/targets_mcmc.npz"

# ---------------------------------------------------------------- 6) MCMC SFT 시드별(GPU 1장씩 나란히)
C3=$W/mcmc_sft/sft_mcmc.py; IT3=7032
if [ ! -f "$SM/s3_done" ]; then
    smoke_train "$C3" "$SM/s3" 1 "$NEED3" 29771 6 load_from="$FIN2"
    touch "$SM/s3_done"
fi
seed_train() {  # 한 시드 = 별도 하위 셸(자기 GPU 1장). 학습 → EMA 변환
    local s=$1 wd=results/${S3}_s$1
    ( ACTIVE=(); LOG=$R/seed$s.log
      train "$C3" "$wd" 1 "$NEED3" 0 "$IT3" --seed "$s"
      ema_convert "$wd" "$IT3" "$C3" ) 7>&-
}
todo=(); for s in $SEEDS; do [ -f "results/${S3}_s$s/iter_${IT3}_ema.pth" ] || todo+=("$s"); done
if [ ${#todo[@]} -gt 0 ]; then
    pids=()
    for s in "${todo[@]}"; do
        seed_train "$s" &
        pids+=($!); log "SFT 시드 $s 시작(하위 셸 $!, 기록 $R/seed$s.log)"; sleep 120   # 다음 시드가 같은 GPU 를 고르지 않게 앞 시드가 GPU 를 잡을 때까지
    done
    rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
    [ $rc = 0 ] || die "SFT 시드 중 실패가 있다($R/seed*.log)"
fi
log "SFT 시드 학습 완료: $SEEDS"

# ---------------------------------------------------------------- 7) train 선택 → val 1회 평가(시드별)
seed_eval() {
    local s=$1 ck=results/${S3}_s$1/iter_${IT3}_ema.pth out=results/eval_${S3}_s$1_ema_det_sel
    ( ACTIVE=(); LOG=$R/seed${s}_eval.log
      local sel=$out/splat_rescore_trainsel
      mkdir -p "$out"
      if [ ! -f "$sel/cfg_options.txt" ]; then
          wait_gpus 1 "$NEEDE"; det_check "$GPUS"
          log "시드 $s splat 선택 train 기록(scene_stride 4) GPU[$GPUS]"
          bg "$GPUS" "$out.splat_sel_dump.log" env HIPAD_DAF_DETERMINISTIC=1 $PY tools/select_splat_rescore.py dump "$TEST" "$ck" \
              --out "$sel" --scene_stride 4 --cfg-options "$BOX"
          watch "$BGPID" || die "splat 선택 train 기록 실패: $out.splat_sel_dump.log"
          CUDA_VISIBLE_DEVICES="" $PY tools/select_splat_rescore.py select "$TEST" --out "$sel" --checkpoint "$ck" \
              > "$out.splat_sel.log" 2>&1 || die "splat 선택 실패: $out.splat_sel.log"
      fi
      read -r -a SELOPT < "$sel/cfg_options.txt"
      log "시드 $s rescore 설정(train 선택): ${SELOPT[*]}"
      if [ ! -f "$out/metrics_summary.json" ]; then
          wait_gpus 1 "$NEEDE"; det_check "$GPUS"
          echo "{\"seed\": $s, \"time\": \"$(date '+%F %T')\", \"checkpoint\": \"$ck\", \"cfg_options\": \"${SELOPT[*]}\", \"out\": \"$out\"}" >> "$R/val_use.jsonl"
          log "시드 $s val 결정적 평가(1회) GPU[$GPUS] → $out"
          bg "$GPUS" "$out/eval_$(date +%m%d_%H%M).log" env HIPAD_DAF_DETERMINISTIC=1 $PY tools/test.py "$TEST" "$ck" --eval bbox \
              --out "$out/results.pkl" --cfg-options evaluation.jsonfile_prefix="$out" "${SELOPT[@]}" cudnn_benchmark=False
          watch "$BGPID" || die "val 평가 실패: $out"
          [ -f "$out/metrics_summary.json" ] || die "metrics_summary.json 없음: $out"
      fi
      if [ ! -f "$out/planning_nusc.json" ]; then
          CUDA_VISIBLE_DEVICES="" $PY tools/eval_nusc_planning.py "$TEST" "$out/results.pkl" --out "$out/planning_nusc.json" \
              > "$out/planning_eval.log" 2>&1 || die "계획 평가 실패: $out"
      fi
      log "시드 $s 최종 평가 완료: $out" ) 7>&-
}
pids=()
for s in $SEEDS; do seed_eval "$s" & pids+=($!); sleep 120; done
rc=0; for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc = 0 ] || die "시드 평가 중 실패가 있다($R/seed*_eval.log)"

# ---------------------------------------------------------------- 8) 요약
SUM=results/${S3}_3seed_det_sel_summary.txt
$PY - "$S3" "$SEEDS" > "$SUM" <<'PYEOF' || die "요약 실패"
import json, sys, numpy as np
S3, seeds = sys.argv[1], sys.argv[2].split()
P = [json.load(open(f"results/eval_{S3}_s{s}_ema_det_sel/planning_nusc.json")) for s in seeds]
D = [json.load(open(f"results/eval_{S3}_s{s}_ema_det_sel/metrics_summary.json")) for s in seeds]
print(f"{S3} 시드 {seeds} EMA, 결정적 커널 + cudnn_benchmark=False, train 선택 splat rescore (LaQ-AD 최종 지정과 같은 절차), val 시드당 1회")
for m in ("L2", "obj_box_col"):
    for h in ("1s", "2s", "3s", "avg"):
        v = np.array([p[m][h] for p in P]); print(f"{m} {h} 평균 {v.mean():.4f} 표준편차 {v.std(ddof=1) if len(v) > 1 else 0:.4f} 시드별 {[round(float(x), 4) for x in v]}")
for k, key in (("mAP", "mean_ap"), ("NDS", "nd_score")):
    v = np.array([d[key] for d in D]); print(f"검출 {k} 평균 {v.mean():.4f} 시드별 {[round(float(x), 4) for x in v]}")
print("기준(LaQ-AD 최종, results/eval_prevfinal_m{0,1,2}_ema_det_sel): mAP .4248 / NDS .5339")
PYEOF
cat "$SUM" | tee -a "$LOG"
log "=== 완료: $SUM (val 사용 기록 $R/val_use.jsonl) ==="
