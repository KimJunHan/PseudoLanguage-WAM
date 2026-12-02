#!/bin/bash
# 수정(2026-11-11): B2D 교사 fold A 병합·교사 A 캐시를 fold A SFT(GPU1) 종료 직후 바로 한다 — 교사 A 샤드 0 은 GPU0(공용), 샤드 1 은 GPU2.
#   바탕 = scripts/vla_teacher/b2d_foldB_merge_cache_early_20261111.sh(검토 통과·실행 중, fold B 판) 와 원본 체인
#   scripts/vla_teacher/chain_b2d_teacher_after_qa.sh(둘 다 수정하지 않음). 환경·변수·SFT_HP·log/die·GPU2 도우미·chain_running·sft_pids·
#   sft_done·sft_prov·merge_prov·merge_run 은 글자 그대로 복사했고, 바꾼 곳은 모두 '# 수정(2026-11-11):' 로 표시.
#   단계: (a) 체인 미실행 확인 → fold A SFT 종료 대기(5분 간격 확인, 30분마다 기록): $M/b2d_sft_foldA_gpu1_move_20261111.log 에
#             'fold A(GPU1) 종료 rc=N' 줄이 있고 fold A SFT 프로세스(argv·cwd 정확 비교)가 없을 때까지. rc≠0 이면 [중단].
#         (b) sft_done A·sft_prov A(체인 3) 끝의 산출 검사 그대로) → merge_run A(CPU fp32, OMP_NUM_THREADS=16 — 체인과 같은 함수)
#         (c) 교사 A 샤드 0·1 / 2 캐시(batch 16, 체인 5) 와 같은 명령). 배치만 다르다: 샤드 0 = GPU0(HIPAD_ALLOW_GPU0=1),
#             샤드 1 = GPU2, 둘 다 CUDA_DEVICE_ORDER=PCI_BUS_ID. 띄우기 전 여유 VRAM 확인(모자라면 5분 간격 대기, 실패 아님):
#             GPU0 ≥ 40(nuScenes 체인 NEED_GB) + 1.2×35 = 82 GiB, GPU2 ≥ 1.2×36 = 44 GiB(교사 B 샤드 실측 35~36 GiB/프로세스).
#   체인의 0)~2)·3) SFT 실행·6) 캐시 검사(--verify 는 두 교사 모두 끝나야 통과)는 하지 않는다 — 두 조기 스크립트가 끝난 뒤 체인 재실행이 한다.
#   단계별 출력 파일은 체인과 같다(b2d_merge_foldA_qa.out, b2d_cache_A_s{k}of2.out — 이어 쓰기), 진행 로그만 따로($M/b2d_foldA_early_20261111.log).
#   체인 로그(b2d_teacher_chain.log)에는 쓰지 않는다(B2D 학생 체인이 그 로그의 '완료'/'[중단]' 줄을 본다).
#   아무 프로세스도 죽이거나 신호를 보내지 않는다(kill -0 존재 확인만). 체인이 돌고 있으면 시작하지 않고(병합·캐시 직전에도 다시 확인),
#   자기 잠금($M/.b2d_foldA_early_20261111.lock)으로 이중 실행을 막는다. 체인 잠금은 '도는지 확인' 때만 잠깐 잡았다 놓는다.
#   주의: 이 스크립트와 fold B 조기 스크립트가 모두 끝나기('===== fold A/B 조기 병합·캐시 완료' 줄) 전에 체인을 다시 띄우면 체인이 같은
#   교사 샤드를 동시에 띄워 같은 색인 파일에 중복 기록할 수 있다 — 체인 재실행은 두 로그의 완료 줄을 확인한 뒤에만.
# 시작(사용자 승인 후에만):
#   setsid nohup bash scripts/vla_teacher/b2d_foldA_merge_cache_g0g2_20261111.sh > /dev/null 2>&1 < /dev/null &
source /home1/irteam/data-vol1/hipad_env.sh          # PATH·LD_LIBRARY_PATH + cd /home1/irteam/data-vol1/src/HiP-AD_refactor
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_VISIBLE_DEVICES=2 OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
M=/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/b2d       # = HiP-AD_refactor/results/vla_teacher/b2d (링크)
QA_RUNNER=results/vla_teacher/b2d/run_qa_full_2fold_b2d_20261029.sh
QA_DIR_ARG=data/vla_teacher/b2d/qa_kf2hz                           # 러너가 train_qa_full.py 에 넘긴 --qa_dir(문자 그대로)
FOLD=/home1/irteam/data-vol1/src/HiP-AD_refactor/data/vla_teacher/b2d/fold_split_b2d_kf2hz.json
CACHE=/home1/irteam/data-vol1/src/HiP-AD/data/bench2drive/laq_cache   # 학생 config teacher_cache_root(data/bench2drive/laq_cache)
L=$M/b2d_foldA_early_20261111.log   # 수정(2026-11-11): 체인 로그와 분리(학생 체인이 체인 로그의 마지막 단계 줄을 본다)
SFT_VRAM_GB=${SFT_VRAM_GB:-65}
CACHE_SHARDS=${CACHE_SHARDS:-2}
CACHE_BATCH=${CACHE_BATCH:-16}
SFT_EPOCHS=${SFT_EPOCHS:-2.0}
SFT_HOLDOUT_EVERY=${SFT_HOLDOUT_EVERY:-400}
# nuScenes 교사 SFT(teacher_meta.json sft_args)·NAVSIM 체인과 같은 값 — 기본값에 기대지 않고 명시
SFT_HP=(--dtype fp32 --sdpa math --rope mrope --system qwen_default --lora_r 16 --lora_alpha 32 --lora_dropout 0.05
        --lora_targets attn_mlp --new_token_init desc --epochs "$SFT_EPOCHS" --batch 8 --accum 2 --lr 2e-4 --weight_decay 0.0
        --warmup 0.03 --clip 1.0 --drop_cmd_p 0.0 --drop_ego_p 0.0 --prev auto --frame_order prev_first
        --holdout_every "$SFT_HOLDOUT_EVERY" --save_every 200 --max_answer_tokens 768 --workers 8 --seed 0)

log() { echo "[$(date '+%F %T')] $*" >> "$L"; }
die() { log "[중단] $*"; exit 1; }

mkdir -p "$M"
# 수정(2026-11-11): 체인 잠금 대신 자기 잠금(이중 실행 방지). 체인 잠금은 잡고 있지 않는다(나중 체인 재실행을 막지 않게).
exec 9> "$M/.b2d_foldA_early_20261111.lock"
flock -n 9 || { echo "이미 다른 fold A 조기 병합·캐시가 실행 중($M/.b2d_foldA_early_20261111.lock)"; exit 1; }
GPU2_FOREIGN_MAX_S=${GPU2_FOREIGN_MAX_S:-7200}
QA_MAX_WAIT_H=${QA_MAX_WAIT_H:-240}
log "===== fold A 조기 병합·캐시 시작 PID $$ (GPU$CUDA_VISIBLE_DEVICES, SFT_VRAM_GB=$SFT_VRAM_GB CACHE_SHARDS=$CACHE_SHARDS CACHE_BATCH=$CACHE_BATCH; 캐시 샤드 0 = GPU0, 샤드 1 = GPU2)"   # 수정(2026-11-11): 시작 줄 문구
[[ "$SFT_EPOCHS" =~ ^[0-9]+(\.[0-9]+)?$ ]] && [[ "$SFT_HOLDOUT_EVERY" =~ ^[1-9][0-9]*$ ]] || die "SFT_EPOCHS='$SFT_EPOCHS' / SFT_HOLDOUT_EVERY='$SFT_HOLDOUT_EVERY' 형식 오류"
log "SFT 사용값: SFT_EPOCHS=$SFT_EPOCHS SFT_HOLDOUT_EVERY=$SFT_HOLDOUT_EVERY (nuScenes·NAVSIM 교사 = 2.0, 400), GPU2_FOREIGN_MAX_S=$GPU2_FOREIGN_MAX_S QA_MAX_WAIT_H=$QA_MAX_WAIT_H"
[[ "$GPU2_FOREIGN_MAX_S" =~ ^[0-9]+$ ]] && [[ "$QA_MAX_WAIT_H" =~ ^[0-9]+$ ]] && [[ "$SFT_VRAM_GB" =~ ^[0-9]+$ ]] \
    && [[ "$CACHE_SHARDS" =~ ^[1-9][0-9]*$ ]] && [[ "$CACHE_BATCH" =~ ^[1-9][0-9]*$ ]] || die "GPU2_FOREIGN_MAX_S / QA_MAX_WAIT_H / SFT_VRAM_GB / CACHE_* 형식 오류"
[ "$SFT_EPOCHS" = "2.0" ] && [ "$SFT_HOLDOUT_EVERY" = "400" ] || log "[경고] SFT_EPOCHS=$SFT_EPOCHS SFT_HOLDOUT_EVERY=$SFT_HOLDOUT_EVERY — nuScenes·NAVSIM 교사(2.0, 400)와 다름"
[ "$CUDA_VISIBLE_DEVICES" = "2" ] || die "GPU2(B2D 전용)만 쓴다"
# 수정(2026-11-11): 나중 체인 재실행(SFT_VRAM_GB=65 CACHE_SHARDS=2 CACHE_BATCH=16)과 값이 같아야 한다 — sft_prov 인자·색인 파일 이름
#   (teacher_A.s{k}of2.jsonl; 다른 샤드 수 색인이 있으면 추출기가 거부)·.out 이름이 그 값으로 정해지므로 다르면 멈춘다.
[ "$SFT_VRAM_GB" = "65" ] && [ "$CACHE_SHARDS" = "2" ] && [ "$CACHE_BATCH" = "16" ] \
    || die "SFT_VRAM_GB=$SFT_VRAM_GB CACHE_SHARDS=$CACHE_SHARDS CACHE_BATCH=$CACHE_BATCH — 체인 재실행 값(65, 2, 16)과 같아야 한다"
# 수정(2026-10-29): 검토 반영 — (b) nvidia-smi 실패·이상 출력은 [중단](종전엔 $(( )) 산술 오류로 흘렀다). 값은 전역 변수로 받는다
#   ($( ) 부분 셸 안의 die 는 체인을 멈추지 못하므로). (a) 기다리는 동안 GPU2 점유 PID 를 10분마다 기록하고, 체인 밖 프로세스가
#   GPU2_FOREIGN_MAX_S 넘게 GPU2 를 쥐고 있으면 무한히 기다리지 않고 [중단].
# 수정(2026-10-29): 2차 검토 — 한 번 실패로 바로 멈추지 않는다: read_gpu2_try(실패 = rc 1 + RG_ERR), read_gpu2(체인 GPU 작업이
#   없을 때만 사용: 1분 간격 3회 실패 → [중단]). 캐시 단계는 read_gpu2_try 로 직접 처리(도는 샤드가 있으면 끝날 때까지 기다린 뒤 [중단]).
read_gpu2_try() {   # → FREE_GB, GPU2_APPS("pid MiB" 줄, GPU2 만)
    local o f u a
    RG_ERR=""
    o=$(nvidia-smi -i 2 --query-gpu=memory.free,uuid --format=csv,noheader,nounits 2>&1) || { RG_ERR="nvidia-smi 실패(GPU2 여유 조회): $(echo "$o" | head -2)"; return 1; }
    o=$(echo "$o" | head -1); f=${o%%,*}; u=${o##*, }
    [[ "$f" =~ ^[0-9]+$ ]] && [[ "$u" == GPU-* ]] || { RG_ERR="nvidia-smi 출력 이상(GPU2 여유): '$o'"; return 1; }
    a=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>&1) || { RG_ERR="nvidia-smi 실패(프로세스 조회): $(echo "$a" | head -2)"; return 1; }
    FREE_GB=$(( f / 1024 ))
    GPU2_APPS=$(echo "$a" | awk -F', ' -v u="$u" '$1==u && $2 ~ /^[0-9]+$/ {print $2, $3}')
}
read_gpu2() {
    local i
    for i in 1 2 3; do
        read_gpu2_try && return 0
        log "[경고] $RG_ERR (시도 $i/3)"; [ $i -lt 3 ] && sleep 60
    done
    die "$RG_ERR — 3회 연속 실패"
}
is_ours() {     # 이 체인($$)의 자손 프로세스인가
    local p=$1
    while [ -n "$p" ] && [ "$p" -gt 1 ]; do
        [ "$p" = "$$" ] && return 0
        p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')
    done
    return 1
}
declare -A FSEEN
# 수정(2026-10-29): 2차 검토 — gpu2_owners 는 기록·계시만(멈추지 않음). 호출 = '자리가 모자라 막힌' 때만 → 외부 PID 의 나이 =
#   그 PID 가 있는 채로 막혀 있던 연속 시간(막히지 않으면 호출자가 FSEEN 을 비운다). 멈출지는 호출자가 foreign_guard 로 정한다.
gpu2_owners() { # → OWNERS(기록 문자열), FOREIGN_N, FOREIGN_AGE(초), FOREIGN_DESC
    local now pid mib tag desc="" old
    now=$(date +%s); declare -A cur=()
    FOREIGN_N=0; FOREIGN_AGE=0; FOREIGN_DESC=""
    while read -r pid mib; do
        [ -n "$pid" ] || continue
        if is_ours "$pid"; then tag="체인"; else
            cur[$pid]=1; [ -n "${FSEEN[$pid]:-}" ] || FSEEN[$pid]=$now
            old=$(( now - FSEEN[$pid] )); tag="외부 ${old}s"
            FOREIGN_N=$((FOREIGN_N + 1))
            [ "$old" -ge "$FOREIGN_AGE" ] && { FOREIGN_AGE=$old; FOREIGN_DESC="PID $pid(${mib} MiB, $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-160))"; }
        fi
        desc="$desc [PID $pid $tag ${mib}MiB $(ps -o args= -p "$pid" 2>/dev/null | cut -c1-80)]"
    done <<< "$GPU2_APPS"
    for pid in "${!FSEEN[@]}"; do [ -n "${cur[$pid]:-}" ] || unset "FSEEN[$pid]"; done
    OWNERS="${desc:- 없음}"
}
foreign_guard() {   # 체인 GPU 작업이 없고 막혀 있을 때만 호출: 외부 점유가 상한을 넘으면 [중단]
    [ "$FOREIGN_N" -gt 0 ] && [ "$FOREIGN_AGE" -gt "$GPU2_FOREIGN_MAX_S" ] && \
        die "$1: 체인 밖 프로세스 $FOREIGN_DESC 가 ${FOREIGN_AGE}초째 GPU2 자리를 막고 있다(상한 ${GPU2_FOREIGN_MAX_S}초) — 무한 대기하지 않고 멈춘다(GPU2 = B2D 전용)"
    return 0
}
wait_gpu2() {   # 필요 GiB 가 빌 때까지 10분 간격(다른 데이터셋 GPU 는 빌리지 않는다). 호출 시점에 체인의 GPU 작업은 없다.
    local need=$1 what=$2
    FSEEN=()
    while : ; do
        read_gpu2
        [ "$FREE_GB" -ge "$need" ] && { log "$what: GPU2 여유 ${FREE_GB} GiB ≥ ${need} GiB → 시작"; FSEEN=(); return 0; }
        gpu2_owners "$what"
        log "$what: GPU2 여유 ${FREE_GB} GiB < ${need} GiB → 10분 뒤 다시 | 점유:$OWNERS"
        foreign_guard "$what"
        sleep 600
    done
}

# ---------------------------------------------------------------- 수정(2026-11-11): (a) 실행 조건 — 체인 미실행, fold A SFT 종료(rc=0) 대기
#   체인 감지: /proc 의 argv 가 [bash, …chain_b2d_teacher_after_qa.sh] 인 프로세스, 또는 체인 잠금을 지금 잡을 수 없음(잡았다 바로 놓음).
#   SFT 프로세스 감지: 체인 1) qa_pids 와 같은 방식(argv·cwd 정확 비교) — [*python*, tools/vla_teacher/train_sft_b2d.py, --fold, F, ...].
REPO_DIR=$(pwd -P)
chain_running() {
    local p a
    for p in /proc/[0-9]*; do
        [ "${p#/proc/}" = "$$" ] && continue
        mapfile -d '' -t a 2>/dev/null < "$p/cmdline" || continue
        [ ${#a[@]} -ge 2 ] && [ "${a[0]##*/}" = "bash" ] && [[ "${a[1]}" == *chain_b2d_teacher_after_qa.sh ]] && { CHAIN_WHO="PID ${p#/proc/}"; return 0; }
    done
    ( flock -n 8 ) 8>> "$M/.b2d_teacher_chain.lock" || { CHAIN_WHO="잠금 $M/.b2d_teacher_chain.lock 잡힘"; return 0; }
    return 1
}
sft_pids() {
    local F=$1 p a out=""
    for p in /proc/[0-9]*; do
        [ "$(readlink "$p/cwd" 2>/dev/null)" = "$REPO_DIR" ] || continue
        mapfile -d '' -t a 2>/dev/null < "$p/cmdline" || continue
        [ ${#a[@]} -ge 4 ] && [[ "${a[0]##*/}" == python* ]] && [ "${a[1]}" = "tools/vla_teacher/train_sft_b2d.py" ] \
            && [ "${a[2]}" = "--fold" ] && [ "${a[3]}" = "$F" ] && out="$out ${p#/proc/}"
    done
    echo $out
}
CHAIN_WHO=""
chain_running && die "(a) B2D 교사 체인이 돌고 있다($CHAIN_WHO) — 이 스크립트는 체인이 멈춰 있을 때만"
# 수정(2026-11-11): fold A SFT(GPU1, move_b2d_sft_foldA_to_gpu1_20261111.sh 의 래퍼가 python 종료 뒤 rc 줄을 $RL 에 붙임) 종료 대기.
#   끝 = rc 줄 있음 ∧ fold A SFT 프로세스(데이터 워커 포함) 없음. rc≠0 → [중단]. rc 줄 없이 프로세스만 사라진 상태가 3회(15분) 이어지면
#   [중단](래퍼가 비정상 종료 — 사람이 확인). 확인 5분 간격, 기록 30분 간격. 대기 상한은 두지 않는다(SFT 남은 step 이 적다).
RL=$M/b2d_sft_foldA_gpu1_move_20261111.log
[ -f "$RL" ] || die "(a) fold A 이동 로그 $RL 없음"
n=0; GONE=0
while : ; do
    PA=$(sft_pids A)
    RCL=$(grep -E 'fold A\(GPU1\) 종료 rc=' "$RL" | tail -1)
    if [ -z "$PA" ] && [ -n "$RCL" ]; then
        RCA=$(echo "$RCL" | sed -E 's/.*종료 rc=([0-9]+).*/\1/')
        log "(a) fold A SFT 종료 확인: '$RCL'"
        [ "$RCA" = "0" ] || die "(a) fold A SFT rc=$RCA — $M/b2d_sft_foldA_qa.out 확인(자동 재시도 없음)"
        break
    fi
    if [ -z "$PA" ]; then GONE=$((GONE + 1)); [ $GONE -ge 3 ] && die "(a) fold A SFT 프로세스가 없는데 $RL 에 종료 rc 줄이 없다(15분) — 래퍼 확인 필요"
    else GONE=0; fi
    [ $((n % 6)) -eq 0 ] && log "(a) fold A SFT 대기(PID 수 $(echo $PA | wc -w), rc 줄 ${RCL:-없음}): $(grep '"step"' "$M/b2d_sft_foldA_qa/train_log.jsonl" 2>/dev/null | grep -v holdout | tail -1 | cut -c1-200)"
    n=$((n + 1)); sleep 300
done
chain_running && die "(a) SFT 대기 중 B2D 교사 체인이 떴다($CHAIN_WHO) — 병합·캐시를 하지 않고 멈춘다"   # 수정(2026-11-11): 대기 뒤 재확인
# ---------------------------------------------------------------- 3) SFT A·B 동시(GPU2)
sft_done() { [ -f "$M/b2d_sft_fold$1_qa/final/teacher_meta.json" ] && [ -f "$M/b2d_sft_fold$1_qa/train_summary.json" ]; }
# '이미 끝난 SFT' 를 건너뛸 때도, 끝난 뒤에도 출처 검사: final·best 메타 args 가 지금 체인이 넘길 인자와 같고(train_sft.resume_arg_diff —
#   재개 비교와 같은 키, 인자는 train_sft_b2d.parse_args 로 B2D 기본 경로를 채워 만든다), fold 분할 해시·QA base(qa_meta sha256)·
#   b2d 출처(GT sha256·특수토큰·K)가 지금 파일과 같고, final·best 가 한 실행(run_id)이어야 한다. 다르면 [중단](조용히 옛 결과를 쓰지 않음).
sft_prov() {
    local F=$1
    CUDA_VISIBLE_DEVICES="" $PY - "$M/b2d_sft_fold${F}_qa" -- --fold "$F" --base "$M/qa_full_fold$F/best" --out "$M/b2d_sft_fold${F}_qa" \
        "${SFT_HP[@]}" --max_vram_gb "$SFT_VRAM_GB" >> "$L" 2>&1 <<'PYEOF'
import json, os, sys
sys.path.insert(0, "tools/vla_teacher")
import b2d_sft_common as BS
import train_sft as T
import train_sft_b2d as TB
from sft_common import file_sha256, load_fold_split
out, argv = sys.argv[1], sys.argv[3:]
a, _ = TB.parse_args(argv)
d, _ = load_fold_split(a.fold_file)
src = BS.check_b2d_sources(a.data_dir, a.fold_file)
bad, metas = [], {}
for tag in ("final", "best"):
    m = metas[tag] = json.load(open(f"{out}/{tag}/teacher_meta.json"))
    diff, missing = T.resume_arg_diff(m.get("args", {}), a)
    bad += [f"{tag} {x}" for x in diff] + [f"{tag} 메타에 없는 인자 {missing}"] * bool(missing)
    if (m.get("fold") or {}).get("fold_sha256") != d["sha256"]:
        bad.append(f"{tag} fold_sha256 {(m.get('fold') or {}).get('fold_sha256')} != {d['sha256']}")
    qsha = file_sha256(os.path.join(a.base, "qa_meta.json"))
    if (m.get("base_chain") or {}).get("qa_meta_sha256") != qsha:
        bad.append(f"{tag} base_chain.qa_meta_sha256 {(m.get('base_chain') or {}).get('qa_meta_sha256')} != 지금 QA best {qsha}")
    rec = m.get("b2d") or {}
    for k in ("gt_sha256", "fold_sha256", "special_tokens_sha256", "action_k"):
        if rec.get(k) != src[k]:
            bad.append(f"{tag} b2d.{k} {str(rec.get(k))[:40]} != 지금 {str(src[k])[:40]}")
rf, rb = metas["final"].get("run_id"), metas["best"].get("run_id")
if not rf or rf != rb:
    bad.append(f"run_id final {rf} / best {rb} — 같은 실행의 산출이 아니다")
sm = json.load(open(f"{out}/train_summary.json"))
if not (metas["best"]["step"] <= metas["final"]["step"] == sm["steps"]):
    bad.append(f"step: best {metas['best']['step']} / final {metas['final']['step']} / train_summary {sm['steps']}")
if bad:
    print("[SFT 출처 불일치]", *bad, sep="\n  ")
    sys.exit(1)
print(f"[SFT 출처 OK] {out}: final·best args = 현재 인자, fold {d['sha256'][:12]}, run_id {rf[:8]}, best {metas['best']['step']} ≤ final {metas['final']['step']}, B2D 자료 해시 일치")
PYEOF
}
declare -A PID RC OFFS   # (체인 3) 의 선언 그대로 — 4)·5) 에서 쓴다)
for F in A; do   # 수정(2026-11-11): fold A 만(체인 3) 끝의 산출 검사 그대로)
    sft_done $F && [ -f "$M/b2d_sft_fold${F}_qa/best/teacher_meta.json" ] || die "SFT fold $F 산출(final·best·train_summary) 없음"
    sft_prov $F || die "3) SFT fold $F 산출의 출처 검사 실패(위 [SFT 출처 불일치])"
    log "3) SFT fold $F 요약 $(cat "$M/b2d_sft_fold${F}_qa/train_summary.json" | tr -d '\n ' | cut -c1-300) | best $($PY -c "import json,sys;m=json.load(open(sys.argv[1]));print(m.get('step'),json.dumps(m.get('holdout')))" "$M/b2d_sft_fold${F}_qa/best/teacher_meta.json")"
done

# ---------------------------------------------------------------- 4) 병합(CPU, fp32) — A·B 동시
# 수정(2026-10-29): 검토 반영 — (c) 병합 출처. 2차 검토 — 기록을 병합 '전에' pending 으로 원자적으로 쓰고(tmp → rename), 병합 성공 뒤
#   commit(pending → chain_merge_provenance.json, rename). 병합 teacher_meta 는 merge_teacher_lora 가 맨 마지막에 쓴다.
#   건너뛰기 검사(check): 확정 기록이 있으면 그것과, 없고 pending 만 있으면(병합 끝 ~ commit 사이 중단) teacher_meta 가 유효하고
#   pending 의 어댑터 sha 가 지금 best 와 같을 때 commit 으로 복구. 비교 항목: merged_from(절대 경로)·merged_dtype fp32·
#   adapter_step(= best step)·run_id(병합 meta = 어댑터 meta)·어댑터 sha256. 어긋나면 [중단](rc 3).
merge_prov() {  # $1 = 병합 폴더, $2 = 어댑터(best), $3 = pending|commit|check
    CUDA_VISIBLE_DEVICES="" $PY - "$1" "$2" "$3" <<'PYEOF'
import hashlib, json, os, sys
out, ad, mode = sys.argv[1:4]
h = hashlib.sha256()
with open(os.path.join(ad, "adapter_model.safetensors"), "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
am = json.load(open(os.path.join(ad, "teacher_meta.json")))
cur = dict(merged_from=os.path.abspath(ad), adapter_sha256=h.hexdigest(), adapter_step=am.get("step"), merged_dtype="fp32",
           run_id=am.get("run_id"))
pp, pend = os.path.join(out, "chain_merge_provenance.json"), os.path.join(out, "chain_merge_provenance.pending.json")
def fail(bad):
    print("[병합 출처 불일치]", *bad, sep="\n  "); sys.exit(1)
if not cur["run_id"]:
    fail([f"{ad}/teacher_meta.json 에 run_id 없음"])
if mode == "pending":
    os.makedirs(out, exist_ok=True)
    json.dump(cur, open(pend + ".tmp", "w"), indent=1); os.replace(pend + ".tmp", pend)
    print(f"[병합 출처 pending] {pend} sha {cur['adapter_sha256'][:12]} step {cur['adapter_step']}"); sys.exit(0)
mp = os.path.join(out, "teacher_meta.json")
m = json.load(open(mp))
got = dict(merged_from=m.get("merged_from"), adapter_step=m.get("adapter_step"), merged_dtype=m.get("merged_dtype"), run_id=m.get("run_id"))
bad = [f"병합 meta {k}: {got[k]!r} != 현재 {cur[k]!r}" for k in got if got[k] != cur[k]]
if os.path.exists(pp):
    rec = json.load(open(pp))
    bad += [f"기록 {k}: {rec.get(k)!r} != 현재 {cur[k]!r}" for k in cur if rec.get(k) != cur[k]]
    if bad:
        fail(bad)
    if os.path.exists(pend):
        os.remove(pend)
    print(f"[병합 출처 OK] {out} ← {ad} sha {cur['adapter_sha256'][:12]} step {cur['adapter_step']}"); sys.exit(0)
if not os.path.exists(pend):
    fail(bad + [f"{pp}·{pend} 둘 다 없음(이 체인이 병합한 기록 없음)"])
rec = json.load(open(pend))
bad += [f"pending {k}: {rec.get(k)!r} != 현재 {cur[k]!r}" for k in cur if rec.get(k) != cur[k]]
if bad:
    fail(bad)
os.replace(pend, pp)   # commit(또는 commit 전 중단 복구)
print(f"[병합 출처 {'기록' if mode == 'commit' else '복구(pending→확정)'}] {pp} sha {cur['adapter_sha256'][:12]} step {cur['adapter_step']}")
PYEOF
}
merge_run() {
    local F=$1 AD=$M/b2d_sft_fold$1_qa/best OUT=$M/b2d_merged_fold$1_qa
    if [ -f "$OUT/teacher_meta.json" ]; then
        merge_prov "$OUT" "$AD" check >> "$M/b2d_merge_fold${F}_qa.out" 2>&1 && { log "4) 병합 fold $F 이미 완료(출처 검사 OK) — 건너뜀"; return 0; }
        log "4) 병합 fold $F: $OUT 의 출처가 지금 SFT best 와 다르거나 기록 없음 — $(grep -A4 '병합 출처 불일치' "$M/b2d_merge_fold${F}_qa.out" | tail -4 | tr '\n' ' ' | cut -c1-400)"; return 3
    fi
    merge_prov "$OUT" "$AD" pending >> "$M/b2d_merge_fold${F}_qa.out" 2>&1 || return 4
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY tools/vla_teacher/merge_teacher_lora.py --adapter "$AD" --out "$OUT" --dtype fp32 --device cpu \
        >> "$M/b2d_merge_fold${F}_qa.out" 2>&1 || return $?
    merge_prov "$OUT" "$AD" commit >> "$M/b2d_merge_fold${F}_qa.out" 2>&1 || return 4
}
# 수정(2026-11-11): 병합은 fold A 만(fold B 는 fold B 조기 스크립트가 병합). 아래 세 줄 = 체인 4) 의 "for F in A B" → "for F in A"
#   (nice 는 붙이지 않는다 — merge_run 을 글자 그대로 두기 위해; fold B 병합은 25 초에 끝났다)
for F in A; do merge_run $F & PID[$F]=$!; log "4) 병합 fold $F 시작(fp32, CPU) PID ${PID[$F]}"; done
for F in A; do wait "${PID[$F]}"; RC[$F]=$?; log "4) 병합 fold $F 종료 rc=${RC[$F]}"; done
for F in A; do [ "${RC[$F]}" -eq 0 ] || die "병합 fold $F rc=${RC[$F]} — $M/b2d_merge_fold${F}_qa.out"; done
# ---------------------------------------------------------------- 5) 교사 캐시(GPU2) — 교사 A·B × 샤드 CACHE_SHARDS
#   교사 A(train.A 로 학습) → train.B + val.B, 교사 B → train.A + val.A. 표본 = B2D 교사 정답의 2 Hz 키프레임 전부(train 47,346 + val 2,583).
#   추출 VRAM 은 B2D 에서 아직 실측이 없다(nuScenes 12 장·batch 16 실측 38.9 GB) → 한 번에 다 띄우지 않고, 앞서 띄운 샤드가 첫 배치를
#   끝낸 뒤(그 프로세스 최대 사용량 도달) nvidia-smi 로 잰 프로세스당 최대 사용량 × 1.2 만큼 GPU2 가 비어 있을 때만 다음 샤드를 띄운다.
#   못 띄운 샤드는 앞 샤드가 끝나 자리가 나면 띄운다(샤드 = 고정 분할이라 결과는 띄우는 순서와 무관).
# 수정(2026-11-11): 이 스크립트는 교사 A 샤드 두 개를 서로 다른 GPU 에 띄운다(샤드 0 = GPU0 공용, 샤드 1 = GPU2) — 체인의 '앞 샤드 첫 배치 뒤
#   실측 × 1.2' 대신, 교사 B 샤드 실측(35~36 GiB/프로세스, batch 16)으로 GPU 별 필요 여유를 정해 두고 여유가 될 때까지 5분 간격으로 기다린다.
#   GPU0: 띄운 뒤에도 nuScenes 체인(scripts/nuscenes/chain_frozen_percep_splat_g0_20261110.sh, NEED_GB=40 여유를 기다림)이 쓸 40 GiB 가
#   남도록 40 + 1.2×35 = 82 GiB. GPU2: 1.2×36 = 44 GiB. 추출기(sft_common.require_gpu_env)는 GPU0 을 HIPAD_ALLOW_GPU0=1 일 때만 받는다.
#   CUDA_DEVICE_ORDER=PCI_BUS_ID → CUDA 번호 = nvidia-smi 번호. 샤드 = 고정 분할([k::n])이라 결과는 어느 GPU·순서와도 무관.
#   한 샤드가 실패(rc≠0)하면 남은 샤드는 띄우지 않고, 도는 샤드는 끝까지 둔다. nvidia-smi 연속 3회 실패면 새로 띄우지 않고 도는 샤드를 기다린 뒤 [중단].
#   우리 샤드가 도는 동안에는 [중단]하지 않는다(무엇에도 신호를 보내지 않음).
chain_running && die "5) 캐시 직전 B2D 교사 체인이 떴다($CHAIN_WHO) — 같은 샤드 중복을 피해 멈춘다"
NUSC_NEED_GB=40
declare -A GPU NEED
GPU[A0]=0; NEED[A0]=$(( NUSC_NEED_GB + (35 * 12 + 9) / 10 ))   # 40 + 42 = 82
GPU[A1]=2; NEED[A1]=$(( (36 * 12 + 9) / 10 ))                  # 44
gpu_free_try() {   # $1 = nvidia-smi 번호 → GFREE_GB (실패 = rc 1 + GF_ERR)
    local o
    GF_ERR=""
    o=$(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits 2>&1) || { GF_ERR="nvidia-smi 실패(GPU$1 여유): $(echo "$o" | head -2)"; return 1; }
    o=$(echo "$o" | head -1 | tr -d ' ')
    [[ "$o" =~ ^[0-9]+$ ]] || { GF_ERR="nvidia-smi 출력 이상(GPU$1 여유): '$o'"; return 1; }
    GFREE_GB=$(( o / 1024 ))
}
pid_gib() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', ' -v p="$1" '$1==p{print int($2/1024)}'; }
QUEUE=()
for ((k = 0; k < CACHE_SHARDS; k++)); do QUEUE+=("A$k"); done
ALL=("${QUEUE[@]}"); RUNNING=(); FAILED=0; n=0; GFAIL=0; GPUFAIL=0
log "5) 교사 캐시 시작 → $CACHE (작업 ${ALL[*]}, batch $CACHE_BATCH, GPU A0=${GPU[A0]}(필요 ${NEED[A0]} GiB) A1=${GPU[A1]}(필요 ${NEED[A1]} GiB))"
while [ ${#QUEUE[@]} -gt 0 ] || [ ${#RUNNING[@]} -gt 0 ]; do
    STILL=()
    for J in "${RUNNING[@]}"; do
        T=${J:0:1}; k=${J:1}; O=$M/b2d_cache_${T}_s${k}of${CACHE_SHARDS}.out
        if kill -0 "${PID[$J]}" 2>/dev/null; then
            STILL+=("$J")
            [ $((n % 6)) -eq 0 ] && log "5) 캐시 teacher_$T 샤드 $k (GPU${GPU[$J]}): $(tail -n +"$(( OFFS[$J] + 1 ))" "$O" | grep '^  \[' | tail -1) | VRAM $(pid_gib "${PID[$J]}") GiB"
        else
            wait "${PID[$J]}"; RC[$J]=$?
            log "5) 캐시 teacher_$T 샤드 $k (GPU${GPU[$J]}) 종료 rc=${RC[$J]} | $(tail -n +"$(( OFFS[$J] + 1 ))" "$O" | grep '^DONE' | tail -1 | cut -c1-400)"
            if [ "${RC[$J]}" -ne 0 ]; then
                FAILED=1
                log "5) 캐시 teacher_$T 샤드 $k 실패: $(grep -E 'Error|거부|실패' "$O" | tail -2 | cut -c1-300) — 남은 샤드는 띄우지 않고, 도는 샤드는 끝까지 둔다"
            fi
        fi
    done
    RUNNING=("${STILL[@]}")
    if [ ${#QUEUE[@]} -gt 0 ] && [ $FAILED -eq 0 ] && [ $GPUFAIL -eq 0 ]; then
        REST=(); bad=0
        for J in "${QUEUE[@]}"; do
            T=${J:0:1}; k=${J:1}; g=${GPU[$J]}; O=$M/b2d_cache_${T}_s${k}of${CACHE_SHARDS}.out
            if ! gpu_free_try "$g"; then bad=1; REST+=("$J"); log "[경고] 5) $GF_ERR"; continue; fi
            if [ "$GFREE_GB" -ge "${NEED[$J]}" ]; then
                OFFS[$J]=$( [ -f "$O" ] && wc -l < "$O" || echo 0 )
                if [ "$g" = "0" ]; then
                    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 \
                    $PY tools/vla_teacher/extract_teacher_cache_b2d.py --teacher $T --model "$M/b2d_merged_fold${T}_qa" --out_root "$CACHE" \
                        --batch "$CACHE_BATCH" --shard $k --num_shards "$CACHE_SHARDS" >> "$O" 2>&1 &
                else
                    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g \
                    $PY tools/vla_teacher/extract_teacher_cache_b2d.py --teacher $T --model "$M/b2d_merged_fold${T}_qa" --out_root "$CACHE" \
                        --batch "$CACHE_BATCH" --shard $k --num_shards "$CACHE_SHARDS" >> "$O" 2>&1 &
                fi
                PID[$J]=$!; RUNNING+=("$J")
                log "5) 캐시 teacher_$T 샤드 $k/$CACHE_SHARDS 시작 PID ${PID[$J]} (GPU$g 여유 ${GFREE_GB} GiB ≥ 필요 ${NEED[$J]} GiB, 로그 $O)"
            else
                REST+=("$J")
                [ $((n % 6)) -eq 0 ] && log "5) 캐시 샤드 $J 대기: GPU$g 여유 ${GFREE_GB} GiB < 필요 ${NEED[$J]} GiB → 5분 뒤 다시"
            fi
        done
        QUEUE=("${REST[@]}")
        if [ $bad -eq 1 ]; then
            GFAIL=$((GFAIL + 1))
            if [ $GFAIL -ge 3 ]; then
                GPUFAIL=1
                log "5) nvidia-smi 연속 3회 실패 — 남은 샤드(${QUEUE[*]})는 띄우지 않고, 도는 샤드(${RUNNING[*]:-없음})가 끝나기를 기다린 뒤 [중단]"
            fi
        else GFAIL=0; fi
    fi
    if [ ${#QUEUE[@]} -gt 0 ] && [ ${#RUNNING[@]} -eq 0 ] && { [ $FAILED -eq 1 ] || [ $GPUFAIL -eq 1 ]; }; then break; fi
    n=$((n + 1))
    sleep 300
done
[ $GPUFAIL -eq 1 ] && [ ${#QUEUE[@]} -gt 0 ] && die "5) nvidia-smi 연속 실패로 중단 — 도는 샤드는 모두 끝났다(남은 샤드 ${QUEUE[*]:-없음}; 체인 재실행하면 색인 기준으로 이어서)"
for J in "${ALL[@]}"; do
    T=${J:0:1}; k=${J:1}
    # 수정(2026-11-11): DONE 줄은 이번 실행에서 붙인 줄(OFFS 뒤)에서만 찾는다(이어 쓰는 .out 의 옛 줄에 속지 않게)
    [ "${RC[$J]:-x}" = "0" ] && tail -n +"$(( ${OFFS[$J]:-0} + 1 ))" "$M/b2d_cache_${T}_s${k}of${CACHE_SHARDS}.out" | grep -q "^DONE teacher_$T shard $k/$CACHE_SHARDS" \
        || die "캐시 teacher_$T 샤드 $k rc=${RC[$J]:-미실행} 또는 DONE 없음(자동 재시도 없음 — 원인 확인 후 다시 실행하면 색인 기준으로 이어서)"
done
log "5) 교사 A 캐시 전 샤드 완료"
# 수정(2026-11-11): 6) 캐시 검사(--verify)는 두 교사 배정이 모두 있어야 통과 → 하지 않는다(체인 재실행이 한다).
log "===== fold A 조기 병합·캐시 완료 — B 스크립트 완료 확인 뒤 체인 재실행 가능"
