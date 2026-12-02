#!/bin/bash
# 수정(2026-10-29): NAVSIM 교사 자동 연결 — QA 2폴드 완료 확인 → LoRA SFT A·B(GPU3 동시) → 병합(CPU fp32) → layer-18 교사 캐시
#   (GPU3, 교사별 샤드) → 캐시 검사. GRPO 없음(사용자 결정: nuScenes GRPO best = step 0 = SFT 가중치와 같았음 → 교사 = QA→SFT).
#   nuScenes 기준 절차: results/vla_teacher/run_sft_qa_2fold.sh → run_grpo_merge_2fold.sh(병합 부분) → run_cache_v2(_par).sh.
#   SFT 하이퍼파라미터 = nuScenes 교사(merged_foldA_qa/teacher_meta.json sft_args)와 같다(아래 SFT_HP 에 명시). NAVSIM 에서 다른 것:
#   자료(navsim_sft_scene_20261019, fold 파일 직접 읽기), 전방 3 캠·화소 128·28·28(QA 와 같음), --max_vram_gb(동시 2 프로세스).
#   규칙: GPU3(NAVSIM 전용)만, 실패(rc≠0)하면 그 자리에서 멈춘다(자동 재시도 없음 — FloatingPointError 포함), 모든 단계 로그.
#   재실행하면 끝난 단계는 건너뛰고(SFT final·병합 teacher_meta·캐시 색인) 끊긴 SFT 는 latest 에서 --resume, 캐시는 색인 기준 이어서.
# 시작(사용자 승인 후에만):
#   setsid nohup bash scripts/vla_teacher/chain_navsim_teacher_after_qa.sh > /dev/null 2>&1 < /dev/null &
#   로그: results/vla_teacher/navsim_teacher_chain.log (단계별 출력은 같은 폴더 navsim_*.out)
# 조정(환경 변수, 기본 = 위 설명 값): SFT_VRAM_GB(65, 프로세스당), CACHE_SHARDS(2, 교사당 → GPU3 에 4 프로세스), CACHE_BATCH(16),
#   SFT_EPOCHS(2.0), SFT_HOLDOUT_EVERY(400) — 뒤의 둘을 바꾸면 nuScenes 교사와 설정이 달라진다(로그에 경고). 사용자 미결정 값이라
#   시작 로그에 실제 사용값을 남긴다. 한 번 시작한 SFT 를 다른 값으로 재개하면 train_sft.py 가 거부한다(재개 인자 비교).
#   GPU3_FOREIGN_MAX_S(7200): GPU3 자리가 모자라 기다리는 동안 체인 밖 프로세스가 이 시간(초) 넘게 GPU3 를 쥐고 있으면 [중단]
#   (체인의 캐시 샤드가 돌고 있으면 멈추지 않는다 — 그 샤드가 끝나면 자리가 난다). QA_MAX_WAIT_H(48): QA 완료 대기 상한.
source /home1/irteam/data-vol1/hipad_env.sh          # PATH·LD_LIBRARY_PATH + cd /home1/irteam/data-vol1/src/HiP-AD_refactor
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_VISIBLE_DEVICES=3 OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
M=/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher           # = HiP-AD_refactor/results/vla_teacher (링크)
NT=/home1/irteam/data-vol1/dl/navsim_v2/teacher
SFTD=$NT/navsim_sft_scene_20261019
FOLD=$NT/navsim/fold_split_navsim.json
QADIR=$NT/navsim
CACHE=/home1/irteam/data-vol1/src/HiP-AD/data/navsim/laq_cache     # 학생 config teacher_cache_root(data/navsim/laq_cache)
L=$M/navsim_teacher_chain.log
SFT_VRAM_GB=${SFT_VRAM_GB:-65}
CACHE_SHARDS=${CACHE_SHARDS:-2}
CACHE_BATCH=${CACHE_BATCH:-16}
SFT_EPOCHS=${SFT_EPOCHS:-2.0}
SFT_HOLDOUT_EVERY=${SFT_HOLDOUT_EVERY:-400}
# nuScenes 교사 SFT 와 같은 값(teacher_meta.json sft_args) — 기본값에 기대지 않고 명시
SFT_HP=(--dtype fp32 --sdpa math --rope mrope --system qwen_default --lora_r 16 --lora_alpha 32 --lora_dropout 0.05
        --lora_targets attn_mlp --new_token_init desc --epochs "$SFT_EPOCHS" --batch 8 --accum 2 --lr 2e-4 --weight_decay 0.0
        --warmup 0.03 --clip 1.0 --drop_cmd_p 0.0 --drop_ego_p 0.0 --prev auto --frame_order prev_first
        --holdout_every "$SFT_HOLDOUT_EVERY" --save_every 200 --max_answer_tokens 768 --workers 8 --seed 0)

log() { echo "[$(date '+%F %T')] $*" >> "$L"; }
die() { log "[중단] $*"; exit 1; }

exec 9> "$M/.navsim_teacher_chain.lock"
flock -n 9 || { echo "이미 다른 NAVSIM 교사 체인이 실행 중($M/.navsim_teacher_chain.lock)"; exit 1; }
GPU3_FOREIGN_MAX_S=${GPU3_FOREIGN_MAX_S:-7200}
QA_MAX_WAIT_H=${QA_MAX_WAIT_H:-48}
log "===== NAVSIM 교사 체인 시작 PID $$ (GPU$CUDA_VISIBLE_DEVICES, SFT_VRAM_GB=$SFT_VRAM_GB CACHE_SHARDS=$CACHE_SHARDS CACHE_BATCH=$CACHE_BATCH)"
# 수정(2026-10-29): 검토 반영 — SFT 에폭·hold-out 간격은 사용자 미결정 → 환경 변수로 받고 실제 사용값을 로그에 남긴다
[[ "$SFT_EPOCHS" =~ ^[0-9]+(\.[0-9]+)?$ ]] && [[ "$SFT_HOLDOUT_EVERY" =~ ^[1-9][0-9]*$ ]] || die "SFT_EPOCHS='$SFT_EPOCHS' / SFT_HOLDOUT_EVERY='$SFT_HOLDOUT_EVERY' 형식 오류"
log "SFT 사용값: SFT_EPOCHS=$SFT_EPOCHS SFT_HOLDOUT_EVERY=$SFT_HOLDOUT_EVERY (nuScenes 교사 = 2.0, 400), GPU3_FOREIGN_MAX_S=$GPU3_FOREIGN_MAX_S QA_MAX_WAIT_H=$QA_MAX_WAIT_H"
[[ "$GPU3_FOREIGN_MAX_S" =~ ^[0-9]+$ ]] && [[ "$QA_MAX_WAIT_H" =~ ^[0-9]+$ ]] || die "GPU3_FOREIGN_MAX_S / QA_MAX_WAIT_H 형식 오류"
[ "$SFT_EPOCHS" = "2.0" ] && [ "$SFT_HOLDOUT_EVERY" = "400" ] || log "[경고] SFT_EPOCHS=$SFT_EPOCHS SFT_HOLDOUT_EVERY=$SFT_HOLDOUT_EVERY — nuScenes 교사(2.0, 400)와 다름"
[ "$CUDA_VISIBLE_DEVICES" = "3" ] || die "GPU3(NAVSIM 전용)만 쓴다"

# 수정(2026-10-29): 검토 반영 — (b) nvidia-smi 실패·이상 출력은 [중단](종전엔 $(( )) 산술 오류로 흘렀다). 값은 전역 변수로 받는다
#   ($( ) 부분 셸 안의 die 는 체인을 멈추지 못하므로). (a) 기다리는 동안 GPU3 점유 PID 를 10분마다 기록하고, 체인 밖 프로세스가
#   GPU3_FOREIGN_MAX_S 넘게 GPU3 를 쥐고 있으면 무한히 기다리지 않고 [중단].
# 수정(2026-10-29): 2차 검토 — 한 번 실패로 바로 멈추지 않는다: read_gpu3_try(실패 = rc 1 + RG_ERR), read_gpu3(체인 GPU 작업이
#   없을 때만 사용: 1분 간격 3회 실패 → [중단]). 캐시 단계는 read_gpu3_try 로 직접 처리(도는 샤드가 있으면 끝날 때까지 기다린 뒤 [중단]).
read_gpu3_try() {   # → FREE_GB, GPU3_APPS("pid MiB" 줄, GPU3 만)
    local o f u a
    RG_ERR=""
    o=$(nvidia-smi -i 3 --query-gpu=memory.free,uuid --format=csv,noheader,nounits 2>&1) || { RG_ERR="nvidia-smi 실패(GPU3 여유 조회): $(echo "$o" | head -2)"; return 1; }
    o=$(echo "$o" | head -1); f=${o%%,*}; u=${o##*, }
    [[ "$f" =~ ^[0-9]+$ ]] && [[ "$u" == GPU-* ]] || { RG_ERR="nvidia-smi 출력 이상(GPU3 여유): '$o'"; return 1; }
    a=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>&1) || { RG_ERR="nvidia-smi 실패(프로세스 조회): $(echo "$a" | head -2)"; return 1; }
    FREE_GB=$(( f / 1024 ))
    GPU3_APPS=$(echo "$a" | awk -F', ' -v u="$u" '$1==u && $2 ~ /^[0-9]+$/ {print $2, $3}')
}
read_gpu3() {
    local i
    for i in 1 2 3; do
        read_gpu3_try && return 0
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
# 수정(2026-10-29): 2차 검토 — gpu3_owners 는 기록·계시만(멈추지 않음). 호출 = '자리가 모자라 막힌' 때만 → 외부 PID 의 나이 =
#   그 PID 가 있는 채로 막혀 있던 연속 시간(막히지 않으면 호출자가 FSEEN 을 비운다). 멈출지는 호출자가 foreign_guard 로 정한다.
gpu3_owners() { # → OWNERS(기록 문자열), FOREIGN_N, FOREIGN_AGE(초), FOREIGN_DESC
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
    done <<< "$GPU3_APPS"
    for pid in "${!FSEEN[@]}"; do [ -n "${cur[$pid]:-}" ] || unset "FSEEN[$pid]"; done
    OWNERS="${desc:- 없음}"
}
foreign_guard() {   # 체인 GPU 작업이 없고 막혀 있을 때만 호출: 외부 점유가 상한을 넘으면 [중단]
    [ "$FOREIGN_N" -gt 0 ] && [ "$FOREIGN_AGE" -gt "$GPU3_FOREIGN_MAX_S" ] && \
        die "$1: 체인 밖 프로세스 $FOREIGN_DESC 가 ${FOREIGN_AGE}초째 GPU3 자리를 막고 있다(상한 ${GPU3_FOREIGN_MAX_S}초) — 무한 대기하지 않고 멈춘다(GPU3 = NAVSIM 전용)"
    return 0
}
wait_gpu3() {   # 필요 GiB 가 빌 때까지 10분 간격(다른 데이터셋 GPU 는 빌리지 않는다). 호출 시점에 체인의 GPU 작업은 없다.
    local need=$1 what=$2
    FSEEN=()
    while : ; do
        read_gpu3
        [ "$FREE_GB" -ge "$need" ] && { log "$what: GPU3 여유 ${FREE_GB} GiB ≥ ${need} GiB → 시작"; FSEEN=(); return 0; }
        gpu3_owners "$what"
        log "$what: GPU3 여유 ${FREE_GB} GiB < ${need} GiB → 10분 뒤 다시 | 점유:$OWNERS"
        foreign_guard "$what"
        sleep 600
    done
}

# ---------------------------------------------------------------- 0) 사전 검사(CPU): NAVSIM 문법 제약 파일
log "0) 문법 제약 파일 검사(answer_grammar_navsim --check, CPU)"
CUDA_VISIBLE_DEVICES="" $PY tools/vla_teacher/answer_grammar_navsim.py --check >> "$M/navsim_grammar_check.out" 2>&1 \
    || die "문법 검사 실패 — $M/navsim_grammar_check.out"
log "0) 문법 검사 PASS"

# ---------------------------------------------------------------- 1) QA 2폴드 완료 대기·확인
# 수정(2026-10-29): 2차 검토 — 부분 문자열 pgrep 대신 /proc 의 argv·cwd 를 정확히 비교(관련 없는 셸·grep 이 걸려 무한 대기하지 않게).
#   러너 = [bash, scripts/vla_teacher/run_qa_navsim.sh, F], 학습 = [*python*, tools/vla_teacher/train_qa_full.py, --fold, F, --qa_dir, $QADIR, ...],
#   둘 다 cwd = 이 저장소. 대기 상한 QA_MAX_WAIT_H 시간 → [중단].
REPO_DIR=$(pwd -P)
qa_pids() {
    local F=$1 p a out=""
    for p in /proc/[0-9]*; do
        [ "${p#/proc/}" = "$$" ] && continue
        [ "$(readlink "$p/cwd" 2>/dev/null)" = "$REPO_DIR" ] || continue
        mapfile -d '' -t a < "$p/cmdline" 2>/dev/null || continue
        if [ ${#a[@]} -eq 3 ] && [ "${a[0]##*/}" = "bash" ] && [ "${a[1]}" = "scripts/vla_teacher/run_qa_navsim.sh" ] && [ "${a[2]}" = "$F" ]; then
            out="$out ${p#/proc/}"
        elif [ ${#a[@]} -ge 6 ] && [[ "${a[0]##*/}" == python* ]] && [ "${a[1]}" = "tools/vla_teacher/train_qa_full.py" ] \
             && [ "${a[2]}" = "--fold" ] && [ "${a[3]}" = "$F" ] && [ "${a[4]}" = "--qa_dir" ] && [ "${a[5]}" = "$QADIR" ]; then
            out="$out ${p#/proc/}"
        fi
    done
    echo $out
}
qa_running() { local q; q=$(qa_pids "$1"); QA_PIDS[$1]="$q"; [ -n "$q" ]; }
declare -A QA_PIDS
QA_T0=$(date +%s)
n=0
while ra=1; rb=1; qa_running A && ra=0; qa_running B && rb=0; [ $ra -eq 0 ] || [ $rb -eq 0 ]; do   # 두 fold 모두 매번 조회(PID 기록)
    [ $(( $(date +%s) - QA_T0 )) -gt $(( QA_MAX_WAIT_H * 3600 )) ] && die "1) QA 가 ${QA_MAX_WAIT_H}시간 넘게 끝나지 않음(PID A:${QA_PIDS[A]:-} B:${QA_PIDS[B]:-}) — 확인 필요"
    if [ $((n % 6)) -eq 0 ]; then
        for F in A B; do
            s=$(grep '"step"' "$M/navsim_qa_full_fold$F/train_log.jsonl" 2>/dev/null | tail -1 | cut -c1-160)
            log "1) QA 진행 중 fold $F (PID${QA_PIDS[$F]:- 없음}): ${s:-기록 없음}"
        done
    fi
    n=$((n + 1)); sleep 600
done
for F in A B; do
    last=$(grep -E "NAVSIM QA fold $F (시작|완료|실패)" "$M/navsim_qa_fold$F.log" | tail -1)
    case "$last" in *"완료"*) ;; *) die "QA fold $F 마지막 상태가 완료가 아니다: '${last}' (로그 $M/navsim_qa_fold$F.log)";; esac
    grep -q "FloatingPointError" "$M/navsim_qa_fold$F.log" && die "QA fold $F 로그에 FloatingPointError — 확인 전 진행 금지"
    CUDA_VISIBLE_DEVICES="" $PY - "$M/navsim_qa_full_fold$F" "$F" "$FOLD" >> "$L" 2>&1 <<'PYEOF' || die "QA fold $F 산출 검사 실패"
import json, sys
sys.path.insert(0, "tools/vla_teacher")
from sft_common import load_fold_split
out, F, ff = sys.argv[1:4]
d, _ = load_fold_split(ff)
fm, bm = json.load(open(f"{out}/final/qa_meta.json")), json.load(open(f"{out}/best/qa_meta.json"))
sm = json.load(open(f"{out}/train_summary.json"))
for name, m in (("final", fm), ("best", bm)):
    assert m["stage"] == "teacher_qa_full" and m["fold"] == F and m["fold_sha256"] == d["sha256"], (name, m.get("fold"))
    assert m["pixels"] == 100352 and m["cams"] == "current 3", (name, m.get("pixels"), m.get("cams"))
assert fm.get("final") is True and sm["steps"] == sm["total"], (fm.get("final"), sm)
print(f"[QA {F}] OK final step {fm['step']} / total {sm['total']}, best step {bm['step']} holdout {json.dumps(bm.get('holdout', {}).get('all'))}")
PYEOF
done
log "1) QA 2폴드 완료 확인"

# ---------------------------------------------------------------- 2) SFT 자료·출처 사전 검사(CPU, dry run)
for F in A B; do
    CUDA_VISIBLE_DEVICES="" $PY tools/vla_teacher/train_sft.py --dry_run --navsim_sft_dir "$SFTD" --fold $F --fold_file "$FOLD" \
        --base "$M/navsim_qa_full_fold$F/best" --out "$M/navsim_sft_fold${F}_qa" "${SFT_HP[@]}" >> "$M/navsim_sft_fold${F}_qa.dry.out" 2>&1 \
        || die "SFT fold $F dry run 실패 — $M/navsim_sft_fold${F}_qa.dry.out"
    log "2) SFT fold $F dry run: $(grep -o '"n_train": [0-9]*, "n_holdout": [0-9]*' "$M/navsim_sft_fold${F}_qa.dry.out" | tail -1) $(grep -o '"total_steps": [0-9]*' "$M/navsim_sft_fold${F}_qa.dry.out" | tail -1)"
done

# ---------------------------------------------------------------- 3) SFT A·B 동시(GPU3)
sft_done() { [ -f "$M/navsim_sft_fold$1_qa/final/teacher_meta.json" ] && [ -f "$M/navsim_sft_fold$1_qa/train_summary.json" ]; }
# 수정(2026-10-29): 검토 반영 — (c) '이미 끝난 SFT' 를 건너뛸 때도 출처 검사: final·best 메타 args 가 지금 체인이 넘길 인자와 같고
#   (train_sft.resume_arg_diff — 재개 비교와 같은 키), fold 분할 해시·QA base 가 같아야 한다. 다르면 [중단](조용히 옛 결과를 쓰지 않음).
sft_prov() {
    local F=$1
    CUDA_VISIBLE_DEVICES="" $PY - "$M/navsim_sft_fold${F}_qa" -- --navsim_sft_dir "$SFTD" --fold "$F" --fold_file "$FOLD"         --base "$M/navsim_qa_full_fold$F/best" --out "$M/navsim_sft_fold${F}_qa" "${SFT_HP[@]}" --max_vram_gb "$SFT_VRAM_GB" >> "$L" 2>&1 <<'PYEOF'
import json, sys
sys.path.insert(0, "tools/vla_teacher")
import os
import train_sft as T
import navsim_sft_common as NS
from sft_common import file_sha256, load_fold_split
out, argv = sys.argv[1], sys.argv[3:]
a = T.parse_args(argv)
d, _ = load_fold_split(a.fold_file)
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
    # 수정(2026-10-29): 2차 검토 — SFT 자료(manifest·fold 파일 2 개) 해시가 지금 파일과 같아야 한다
    ns = (m.get("fold") or {}).get("navsim_sft") or {}
    man_p = os.path.join(a.navsim_sft_dir, "manifest.json")
    if ns.get("manifest_sha256") != NS.sha256_file(man_p):
        bad.append(f"{tag} SFT manifest sha256 {str(ns.get('manifest_sha256'))[:12]} != 지금 {man_p}")
    for part, fi in (ns.get("files") or {}).items():
        if not os.path.exists(fi["path"]) or NS.sha256_file(fi["path"]) != fi["sha256"]:
            bad.append(f"{tag} SFT 자료 {part} {fi['path']} 해시가 기록({fi['sha256'][:12]})과 다름")
    if not ns.get("files"):
        bad.append(f"{tag} meta.fold.navsim_sft.files 없음")
# 같은 실행(run_id)·best step ≤ final step = train_summary steps
rf, rb = metas["final"].get("run_id"), metas["best"].get("run_id")
if not rf or rf != rb:
    bad.append(f"run_id final {rf} / best {rb} — 같은 실행의 산출이 아니다")
sm = json.load(open(f"{out}/train_summary.json"))
if not (metas["best"]["step"] <= metas["final"]["step"] == sm["steps"]):
    bad.append(f"step: best {metas['best']['step']} / final {metas['final']['step']} / train_summary {sm['steps']}")
if bad:
    print("[SFT 출처 불일치]", *bad, sep="\n  ")
    sys.exit(1)
print(f"[SFT 출처 OK] {out}: final·best args = 현재 인자, fold {d['sha256'][:12]}, run_id {rf[:8]}, best {metas['best']['step']} ≤ final {metas['final']['step']}, 자료 해시 일치")
PYEOF
}
sft_run() {
    local F=$1 OUT=$M/navsim_sft_fold$1_qa RES=()
    [ -f "$OUT/latest/trainer_state.pt" ] && RES=(--resume)
    $PY tools/vla_teacher/train_sft.py --navsim_sft_dir "$SFTD" --fold "$F" --fold_file "$FOLD" --base "$M/navsim_qa_full_fold$F/best" \
        --out "$OUT" "${SFT_HP[@]}" --max_vram_gb "$SFT_VRAM_GB" "${RES[@]}" >> "$M/navsim_sft_fold${F}_qa.out" 2>&1
}
declare -A PID RC OFFS
TODO=""
for F in A B; do
    if sft_done $F; then
        sft_prov $F || die "3) SFT fold $F: 이미 있는 final/best 가 지금 인자·분할과 다르다(위 [SFT 출처 불일치]) — 건너뛰지 않고 멈춘다"
        log "3) SFT fold $F 이미 완료(출처 검사 OK) — 건너뜀"
    else TODO="$TODO $F"; fi
done
if [ -n "$TODO" ]; then
    wait_gpu3 $(( SFT_VRAM_GB * $(echo $TODO | wc -w) )) "3) SFT${TODO}"
    for F in $TODO; do
        sft_run $F & PID[$F]=$!
        log "3) SFT fold $F 시작 PID ${PID[$F]} (출력 $M/navsim_sft_fold${F}_qa, 로그 navsim_sft_fold${F}_qa.out)"
        sleep 120
    done
    left="$TODO"; n=0
    while [ -n "$(echo $left)" ]; do
        sleep 300; n=$((n + 1))
        for F in $left; do
            if ! kill -0 "${PID[$F]}" 2>/dev/null; then
                wait "${PID[$F]}"; RC[$F]=$?
                log "3) SFT fold $F 종료 rc=${RC[$F]}"
                [ "${RC[$F]}" -eq 0 ] || log "3) SFT fold $F 실패: $(grep -E 'Error|error' "$M/navsim_sft_fold${F}_qa.out" | tail -2 | cut -c1-300) — 다른 fold 는 끝까지 두고 체인은 멈춘다"
                left=$(echo $left | tr ' ' '\n' | grep -v "^$F$" | tr '\n' ' ')
            elif [ $((n % 12)) -eq 0 ]; then
                log "3) SFT fold $F: $(grep '"step"' "$M/navsim_sft_fold${F}_qa/train_log.jsonl" 2>/dev/null | grep -v holdout | tail -1 | cut -c1-260)"
            fi
        done
    done
    for F in $TODO; do [ "${RC[$F]}" -eq 0 ] || die "SFT fold $F rc=${RC[$F]} (자동 재시도 없음)"; done
fi
for F in A B; do
    sft_done $F && [ -f "$M/navsim_sft_fold${F}_qa/best/teacher_meta.json" ] || die "SFT fold $F 산출(final·best·train_summary) 없음"
    sft_prov $F || die "3) SFT fold $F 산출의 출처 검사 실패(위 [SFT 출처 불일치])"
    log "3) SFT fold $F 요약 $(cat "$M/navsim_sft_fold${F}_qa/train_summary.json" | tr -d '\n ' | cut -c1-300) | best $($PY -c "import json,sys;m=json.load(open(sys.argv[1]));print(m.get('step'),json.dumps(m.get('holdout')))" "$M/navsim_sft_fold${F}_qa/best/teacher_meta.json")"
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
    local F=$1 AD=$M/navsim_sft_fold$1_qa/best OUT=$M/navsim_merged_fold$1_qa
    if [ -f "$OUT/teacher_meta.json" ]; then
        merge_prov "$OUT" "$AD" check >> "$M/navsim_merge_fold${F}_qa.out" 2>&1 && { log "4) 병합 fold $F 이미 완료(출처 검사 OK) — 건너뜀"; return 0; }
        log "4) 병합 fold $F: $OUT 의 출처가 지금 SFT best 와 다르거나 기록 없음 — $(grep -A4 '병합 출처 불일치' "$M/navsim_merge_fold${F}_qa.out" | tail -4 | tr '\n' ' ' | cut -c1-400)"; return 3
    fi
    merge_prov "$OUT" "$AD" pending >> "$M/navsim_merge_fold${F}_qa.out" 2>&1 || return 4
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 $PY tools/vla_teacher/merge_teacher_lora.py --adapter "$AD" --out "$OUT" --dtype fp32 --device cpu \
        >> "$M/navsim_merge_fold${F}_qa.out" 2>&1 || return $?
    merge_prov "$OUT" "$AD" commit >> "$M/navsim_merge_fold${F}_qa.out" 2>&1 || return 4
}
for F in A B; do merge_run $F & PID[$F]=$!; log "4) 병합 fold $F 시작(fp32, CPU) PID ${PID[$F]}"; done
for F in A B; do wait "${PID[$F]}"; RC[$F]=$?; log "4) 병합 fold $F 종료 rc=${RC[$F]}"; done
for F in A B; do [ "${RC[$F]}" -eq 0 ] || die "병합 fold $F rc=${RC[$F]} — $M/navsim_merge_fold${F}_qa.out"; done

# ---------------------------------------------------------------- 5) 교사 캐시(GPU3) — 교사 A·B × 샤드 CACHE_SHARDS
#   교사 A(train.A 로 학습) → train.B + val.B(navtest 절반), 교사 B → train.A + val.A. 표본 = navtrain 전 프레임 + navtest 전 프레임.
#   추출 VRAM 은 NAVSIM 에서 아직 실측이 없다(nuScenes 12 장·batch 16 실측 38.9 GB) → 한 번에 다 띄우지 않고, 앞서 띄운 샤드가 첫 배치를
#   끝낸 뒤(그 프로세스 최대 사용량 도달) nvidia-smi 로 잰 프로세스당 최대 사용량 × 1.2 만큼 GPU3 가 비어 있을 때만 다음 샤드를 띄운다.
#   못 띄운 샤드는 앞 샤드가 끝나 자리가 나면 띄운다(샤드 = 고정 분할이라 결과는 띄우는 순서와 무관).
#   수정(2026-10-29): 2차 검토 — 체인의 샤드가 도는 동안에는 절대 [중단]하지 않는다: (i) nvidia-smi 실패는 경고·재시도, 연속 3회면
#   새 샤드를 더 띄우지 않고 도는 샤드가 끝나기를 기다린 뒤 [중단]. (ii) 체인 밖 장기 점유 [중단]은 '체인 샤드가 하나도 없고,
#   자리가 모자라고, 외부 PID 가 있을 때'만(그 연속 시간이 GPU3_FOREIGN_MAX_S 초과). 샤드가 돌면 그 샤드가 끝나 자리가 나므로 기다린다.
proc_gib() { [ "$GOK" -eq 1 ] && echo "$GPU3_APPS" | awk -v p="$1" '$1==p{print int($2/1024)}'; }
QUEUE=()
for ((k = 0; k < CACHE_SHARDS; k++)); do QUEUE+=("A$k" "B$k"); done
ALL=("${QUEUE[@]}"); RUNNING=(); FAILED=0; PEAK=0; n=0; GFAIL=0; GPUFAIL=0; GOK=0
log "5) 교사 캐시 시작 → $CACHE (작업 ${ALL[*]}, batch $CACHE_BATCH)"
FSEEN=()
while [ ${#QUEUE[@]} -gt 0 ] || [ ${#RUNNING[@]} -gt 0 ]; do
    if read_gpu3_try; then GOK=1; GFAIL=0
    else
        GOK=0; GFAIL=$((GFAIL + 1))
        log "[경고] 5) $RG_ERR (연속 ${GFAIL}회, 도는 샤드: ${RUNNING[*]:-없음})"
        if [ $GFAIL -ge 3 ] && [ $GPUFAIL -eq 0 ]; then
            GPUFAIL=1
            log "5) nvidia-smi 연속 3회 실패 — 남은 샤드(${QUEUE[*]})는 띄우지 않고, 도는 샤드(${RUNNING[*]:-없음})가 끝나기를 기다린 뒤 [중단]"
        fi
    fi
    STILL=()
    for J in "${RUNNING[@]}"; do
        T=${J:0:1}; k=${J:1}; O=$M/navsim_cache_${T}_s${k}of${CACHE_SHARDS}.out
        if kill -0 "${PID[$J]}" 2>/dev/null; then
            STILL+=("$J"); u=$(proc_gib "${PID[$J]}"); [ -n "$u" ] && [ "$u" -gt "$PEAK" ] && PEAK=$u
            [ $((n % 12)) -eq 0 ] && log "5) 캐시 teacher_$T 샤드 $k: $(grep '^  \[' "$O" | tail -1) | VRAM ${u:-?} GiB"
        else
            wait "${PID[$J]}"; RC[$J]=$?
            log "5) 캐시 teacher_$T 샤드 $k 종료 rc=${RC[$J]} | $(grep '^DONE' "$O" | tail -1 | cut -c1-400)"
            if [ "${RC[$J]}" -ne 0 ]; then
                FAILED=1
                log "5) 캐시 teacher_$T 샤드 $k 실패: $(grep -E 'Error|거부|실패' "$O" | tail -2 | cut -c1-300) — 남은 샤드는 띄우지 않고, 도는 샤드는 끝까지 둔다"
            fi
        fi
    done
    RUNNING=("${STILL[@]}")
    if [ ${#QUEUE[@]} -gt 0 ] && [ $FAILED -eq 0 ] && [ $GPUFAIL -eq 0 ] && [ $GOK -eq 1 ]; then
        warm=0
        for J in "${RUNNING[@]}"; do
            T=${J:0:1}; k=${J:1}
            tail -n +"$(( OFFS[$J] + 1 ))" "$M/navsim_cache_${T}_s${k}of${CACHE_SHARDS}.out" | grep -q '^  \[' || warm=1   # 이번 실행에서 첫 배치 끝남?
        done
        need=40; [ ${#RUNNING[@]} -gt 0 ] && need=$(( PEAK * 12 / 10 + 1 ))
        free=$FREE_GB
        if [ $warm -eq 0 ] && [ "$free" -ge "$need" ]; then
            FSEEN=()
            J=${QUEUE[0]}; QUEUE=("${QUEUE[@]:1}"); T=${J:0:1}; k=${J:1}; O=$M/navsim_cache_${T}_s${k}of${CACHE_SHARDS}.out
            OFFS[$J]=$( [ -f "$O" ] && wc -l < "$O" || echo 0 )
            $PY tools/vla_teacher/extract_teacher_cache_navsim.py --teacher $T --model "$M/navsim_merged_fold${T}_qa" --out_root "$CACHE" \
                --batch "$CACHE_BATCH" --shard $k --num_shards "$CACHE_SHARDS" >> "$O" 2>&1 &
            PID[$J]=$!; RUNNING+=("$J")
            log "5) 캐시 teacher_$T 샤드 $k/$CACHE_SHARDS 시작 PID ${PID[$J]} (GPU3 여유 ${free} GiB ≥ 필요 ${need} GiB, 프로세스 최대 ${PEAK} GiB, 로그 $O)"
            sleep 60; continue
        elif [ $warm -eq 0 ]; then   # 자리가 모자라 막힘
            gpu3_owners "5) 캐시 샤드 ${QUEUE[0]} 대기"
            [ $((n % 2)) -eq 0 ] && log "5) 캐시 샤드 ${QUEUE[0]} 대기: GPU3 여유 ${free} GiB < 필요 ${need} GiB | 점유:$OWNERS"
            # 체인 샤드가 없을 때만 외부 점유 시간을 센다(샤드가 돌면 그 샤드가 끝나 자리가 날 수 있으므로 세지 않고 기다린다)
            if [ ${#RUNNING[@]} -eq 0 ]; then foreign_guard "5) 캐시 샤드 ${QUEUE[0]} 대기"; else FSEEN=(); fi
        else
            FSEEN=()                 # 앞 샤드 첫 배치 대기 — 자리 때문에 막힌 것이 아님
        fi
    fi
    if [ ${#QUEUE[@]} -gt 0 ] && [ ${#RUNNING[@]} -eq 0 ] && { [ $FAILED -eq 1 ] || [ $GPUFAIL -eq 1 ]; }; then break; fi
    n=$((n + 1))
    if [ $GOK -eq 0 ] && [ ${#RUNNING[@]} -eq 0 ]; then sleep 60; else sleep 300; fi
done
[ $GPUFAIL -eq 1 ] && [ ${#QUEUE[@]} -gt 0 ] && die "5) nvidia-smi 연속 실패로 중단 — 도는 샤드는 모두 끝났다(남은 샤드 ${QUEUE[*]:-없음}; 체인 재실행하면 색인 기준으로 이어서)"
for J in "${ALL[@]}"; do
    T=${J:0:1}; k=${J:1}
    [ "${RC[$J]:-x}" = "0" ] && grep -q "^DONE teacher_$T shard $k/$CACHE_SHARDS" "$M/navsim_cache_${T}_s${k}of${CACHE_SHARDS}.out" \
        || die "캐시 teacher_$T 샤드 $k rc=${RC[$J]:-미실행} 또는 DONE 없음(자동 재시도 없음 — 원인 확인 후 체인 재실행하면 색인 기준으로 이어서)"
done
log "5) 교사 캐시 전 샤드 완료"

# ---------------------------------------------------------------- 6) 캐시 검사(CPU): 배정 전부 × 7 폴더, 색인 layout_ok, 학생 info 프레임 집합
log "6) 캐시 검사 시작(--verify --infos)"
CUDA_VISIBLE_DEVICES="" $PY tools/vla_teacher/extract_teacher_cache_navsim.py --verify --infos --out_root "$CACHE" >> "$M/navsim_cache_verify.out" 2>&1
rc=$?
log "6) 캐시 검사 rc=$rc | $(grep -E '^\[verify\] (OK|FAIL)|색인 통계' "$M/navsim_cache_verify.out" | tail -2 | tr '\n' ' ' | cut -c1-500)"
[ $rc -eq 0 ] || die "캐시 검사 실패 — $M/navsim_cache_verify.out"
log "===== NAVSIM 교사 체인 완료(QA→SFT→병합→캐시 $CACHE)"
