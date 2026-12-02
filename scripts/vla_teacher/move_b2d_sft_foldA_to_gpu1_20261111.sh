#!/bin/bash
# 수정(2026-11-11): 사용자 결정 "Move to GPU1" — B2D 교사 SFT fold A 를 공유 GPU0(≈50 s/step)에서 GPU1(빈 GPU)로 옮긴다.
#   1) 확인: 교사 체인 본체(3575321)·fold A 하위 셸(1864775)·fold A python(1864777)의 명령줄이 예상과 같고, fold B python(1865243)이 살아 있고,
#      GPU1 에 계산 프로세스가 없고, latest/teacher_meta.json step 이 정수이고 latest.tmp·latest.old 가 없다(저장 중 아님).
#   2) 정지(PID 로만): 체인 본체·fold A 하위 셸을 먼저 TERM(체인에 trap 이 없어 '[중단]' 줄을 남기지 않음 → B2D 학생 체인은 계속 대기),
#      그다음 fold A python 과 그 자식(데이터 워커)을 TERM, 120 초 안에 안 끝나면 그 PID 들만 KILL. fold B 는 건드리지 않는다
#      (같은 프로세스 그룹이라 그룹 kill 금지).
#   3) 확인: fold B 살아 있음, latest step 이 정지 전과 같고 latest.tmp·latest.old 없음.
#   4) 재개: 정지 전 /proc 에서 읽은 fold A 명령줄 그대로 + --resume, CUDA_VISIBLE_DEVICES=1(이 값이면 train_sft_b2d.gpu_override 는 무시),
#      같은 .out 에 이어 쓰기. 종료 rc 를 $RL 에 남긴다.
#   이후(별도): 두 fold 가 모두 rc=0 으로 끝나면 교사 체인을 같은 환경(SFT_VRAM_GB=65 CACHE_SHARDS=2 CACHE_BATCH=16, GPU2)으로 다시 띄워
#   병합·캐시를 한다(끝난 SFT 는 체인이 출처 검사 후 건너뜀).
set -u
R=/home1/irteam/data-vol1/src/HiP-AD_refactor
M=/home1/irteam/data-vol1/src/HiP-AD/results/vla_teacher/b2d
OUT=$M/b2d_sft_foldA_qa
RL=$M/b2d_sft_foldA_gpu1_move_20261111.log
CHAIN=3575321; SUB=1864775; FA=1864777; FB=1865243
log() { echo "[$(date '+%F %T')] $*" | tee -a "$RL"; }
die() { log "[중단] $*"; exit 1; }
cmd() { tr '\0' ' ' < /proc/$1/cmdline 2>/dev/null; }

# 1) 확인
cmd $CHAIN | grep -q "^bash scripts/vla_teacher/chain_b2d_teacher_after_qa.sh" || die "PID $CHAIN 가 교사 체인이 아니다: $(cmd $CHAIN)"
cmd $SUB   | grep -q "^bash scripts/vla_teacher/chain_b2d_teacher_after_qa.sh" || die "PID $SUB 가 체인 하위 셸이 아니다: $(cmd $SUB)"
[ "$(ps -o ppid= -p $FA | tr -d ' ')" = "$SUB" ] || die "fold A python($FA)의 부모가 $SUB 가 아니다"
cmd $FA | grep -q "tools/vla_teacher/train_sft_b2d.py --fold A " || die "PID $FA 가 fold A SFT 가 아니다: $(cmd $FA)"
cmd $FB | grep -q "tools/vla_teacher/train_sft_b2d.py --fold B " || die "fold B python($FB)이 없다"
cmd $FA | grep -q -- "--resume" && die "fold A 명령줄에 이미 --resume 이 있다(예상 밖)"
[ -z "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)" ] || die "GPU1 사용 중"
[ -e "$OUT/latest.tmp" ] || [ -e "$OUT/latest.old" ] && die "latest 교체 중(latest.tmp/old 있음) — 나중에 다시"
step() { python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['step'])" "$OUT/latest/teacher_meta.json"; }
S0=$(step) || die "latest step 읽기 실패"
[[ "$S0" =~ ^[0-9]+$ ]] || die "latest step 이상: $S0"
CUR=$(tail -1 "$OUT/train_log.jsonl" | grep -oE '"step": [0-9]+' | grep -oE '[0-9]+')
# 수정(검토 A): 로그는 10 step 마다 — 실제 step 은 CUR+9 까지라 여유 13 #이전 -ge 3
[ $(( (CUR / 200 + 1) * 200 - CUR )) -ge 13 ] || die "다음 저장(step $(( (CUR / 200 + 1) * 200 )))이 임박(현재 $CUR) — 저장 뒤 다시"
mapfile -d '' ARGV < /proc/$FA/cmdline || die "fold A 명령줄 읽기 실패"
mapfile -d '' ENVV < /proc/$FA/environ || die "fold A 환경 읽기 실패"   # 수정(검토 A·B): 원래 환경(PYTHONPATH=. 등) 그대로
CWD=$(readlink /proc/$FA/cwd); [ "$CWD" = "$R" ] || die "fold A cwd=$CWD (예상 $R)"
KIDS=$(ps -o pid= --ppid $FA | tr '\n' ' ')
log "확인 OK: latest step $S0, 로그 step $CUR(→ $((CUR - S0)) step 재계산), fold A 자식 [$KIDS], 명령줄 ${#ARGV[@]} 토큰"

# 2) 정지(PID 로만)
kill -TERM $CHAIN $SUB 2>/dev/null; sleep 3
for p in $CHAIN $SUB; do kill -0 $p 2>/dev/null && die "체인 PID $p 가 TERM 뒤에도 살아 있다(fold A 는 아직 건드리지 않음)"; done
log "교사 체인 본체·fold A 하위 셸 종료"
kill -TERM $FA 2>/dev/null
for i in $(seq 1 24); do
    alive=""; for p in $FA $KIDS; do kill -0 $p 2>/dev/null && alive="$alive $p"; done
    [ -z "$alive" ] && break; sleep 5
done
if [ -n "$alive" ]; then log "120 초 뒤에도 살아 있음:$alive → KILL"; kill -KILL $alive 2>/dev/null; sleep 5; fi
for p in $FA $KIDS; do kill -0 $p 2>/dev/null && die "fold A PID $p 가 아직 살아 있다"; done
log "fold A 종료(GPU0 해제)"

# 3) 확인
kill -0 $FB 2>/dev/null || die "fold B($FB)가 죽었다 — 즉시 확인 필요"
[ -e "$OUT/latest.tmp" ] || [ -e "$OUT/latest.old" ] && die "정지 뒤 latest.tmp/old 가 남았다 — 재개 전 확인"
[ "$(step)" = "$S0" ] || die "latest step 이 바뀌었다($S0 → $(step)) — 재개 전 확인"

# 4) GPU1 에서 재개
[ -z "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)" ] || die "재개 직전 GPU1 사용 중"
cd "$R" || die "cd $R"
echo "[$(date '+%F %T')] ===== fold A 재개(GPU1, latest step $S0) — move_b2d_sft_foldA_to_gpu1_20261111.sh =====" >> "$M/b2d_sft_foldA_qa.out"
# 수정(검토 A·B): rc 는 python 직후 변수에 담는다(이전엔 $(date) 가 $? 를 덮어씀), 환경 = fold A 원래 environ + GPU 두 값, 경로는 위치 인자로
env -i "${ENVV[@]}" CUDA_VISIBLE_DEVICES=1 CUDA_DEVICE_ORDER=PCI_BUS_ID \
  setsid bash -c 'o=$1; l=$2; shift 2; "$@" >> "$o" 2>&1 < /dev/null; rc=$?; echo "[$(date "+%F %T")] fold A(GPU1) 종료 rc=$rc" >> "$l"' \
  _ "$M/b2d_sft_foldA_qa.out" "$RL" "${ARGV[@]}" --resume < /dev/null > /dev/null 2>&1 &
W=$!; log "fold A 재개 기동(GPU1) 래퍼 PID $W: ${ARGV[*]} --resume"
sleep 90
NP=$(nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')
log "90 초 뒤 GPU1: ${NP:-없음}, 래퍼 자식(python) PID $(pgrep -P $W | tr '\n' ' ')"
tail -n 5 "$M/b2d_sft_foldA_qa.out" | cut -c1-200 | tee -a "$RL"
