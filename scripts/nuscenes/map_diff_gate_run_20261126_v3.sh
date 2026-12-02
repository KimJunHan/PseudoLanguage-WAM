#!/bin/bash
# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산 정제 관문" — 관문 실행기(GPU0 공유, 새 파일).
# 수정(2026-11-26 v3, main 지시): 교사 생성 예약은 미사용분 max(0, 예약 − GPU0 교사 생성 프로세스 사용량)만 뺀다(v2 는 이중 계산).
# 수정(2026-11-26 v2, main 지시): 동시 학습 최대 2, 병합 교사 생성 예약(results/teacher_world_model_20261126/wm_full/GPU0_RESERVE_GB)을 여유에서 뺌. 그 밖 같음. 규칙 docs/nusc_map_lang_diffusion_20261126.md §4(측정 전 고정).
#   순서: GPU 실제 자료 시험 → 2 optimizer step 스모크(메모리 잼) → 학습 4 개(lang/mask × 시드 0·1, 동시 최대 2 개) → 각 추론(GPU) → 평가(CPU, 뒤에서)
#         → 보조 평가(lang 시드 0 을 정제기 없이) → 판정(tools/nusc_map_diffusion/decide.py, DN 관문 끔 갈래 평가가 끝나야 함).
#   GPU0 공유 규칙(문서 §4): 띄우기 전 여유 ≥ 필요 + 10 GB. DN 관문이 시드 사이 전환 중이면 기다린다. PCG v2 시험판 실행기가 살아 있으면 16 GB 를 더 남긴다.
#   중지: touch results/nusc_map_lang_diffusion_20261126/STOP. B2D 로그에 새 VK_ERROR_DEVICE_LOST → 즉시 중지(자기 작업 정리).
#   첫 학습 기동 뒤 36 시간 지나면 중지(1.5 일 상한). 실패하면 그 자리에서 멈춘다(재시도·건너뛰기 없음).
set -u
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh
export CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 PYTHONPATH=.
ROOT=results/nusc_map_lang_diffusion_20261126
CFGD=configs/nuscenes/v2_teacher/stage1/map_diff_gate
DNR=results/nusc_dn_gate_20261126
FOLDLOGS="results/b2d_closedloop_220_20261124/foldA_resume_20261126.log results/b2d_closedloop_220_20261124/foldB.log evaluation/b2d_grpo_full_s0_b2d220_foldA evaluation/b2d_grpo_full_s0_b2d220_foldB"
MAXC=${MAXC:-2}   # 수정(11-26 v2, main 지시): 병합 교사 생성(본 경로)이 GPU0 를 함께 쓰므로 동시 학습 최대 2
mkdir -p $ROOT
log() { echo "[$(date '+%F %T')] $*" | tee -a $ROOT/run.log; }
devlost() { grep -rl --include="*.log" "VK_ERROR_DEVICE_LOST" $FOLDLOGS 2>/dev/null | wc -l; }
DL0=$(devlost)
T_FIRST=""
declare -A TP=()
killall_mine() { for p in "${TP[@]}"; do pkill -P $p 2>/dev/null; kill $p 2>/dev/null; done; pkill -P $$ 2>/dev/null; }
guard() {
  [ -f $ROOT/STOP ] && { log "STOP 파일 → 중지"; killall_mine; exit 3; }
  local n; n=$(devlost)
  [ "$n" -gt "$DL0" ] && { log "B2D 로그에 새 VK_ERROR_DEVICE_LOST($DL0→$n) → 중지(내 GPU0 작업 정리)"; killall_mine; exit 4; }
  if [ -n "$T_FIRST" ] && [ $(( $(date +%s) - T_FIRST )) -gt $((36*3600)) ]; then log "첫 학습 뒤 36 시간 → 중지(상한)"; killall_mine; exit 5; fi
  return 0
}
free_gb() { nvidia-smi -i 0 --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print int(($1-$2)/1024)}'; }
dn_ok() {   # DN 관문이 메모리를 새로 잡는 전환 중이 아니면 0
  pgrep -f "dn_gate_run_20261126.sh" >/dev/null || return 0
  if [ -f $DNR/eval_off_s1/meta.json ] && [ -f $DNR/eval_on_s1/meta.json ]; then return 0; fi   # 시드 1 추론까지 끝(이후 CPU 평가만)
  for arm in off on; do
    local ts; ts=$(grep "학습 $arm s1 시작" $DNR/run.log 2>/dev/null | tail -1 | sed 's/^\[\([^]]*\)\].*/\1/')
    [ -n "$ts" ] || return 1                                                                  # 시드 1 학습 아직 안 띄움(시드 0 단계 또는 전환 중)
    [ $(( $(date +%s) - $(date -d "$ts" +%s) )) -gt 900 ] || return 1                         # 띄운 지 15 분 안(메모리 잡는 중)
    [ -f $DNR/train_${arm}_s1/DONE ] && return 1                                              # 시드 1 학습 끝 → 추론 단계(끝날 때까지 기다림)
  done
  return 0
}
reserve_gb() {   # 수정(11-26 VRAM 최대 활용): PCG v2 시험판이 학습→생성 전환 중(실행기는 살아 있고 그 GPU 프로세스는 없음)일 때만 16 GB 를 남긴다
  pgrep -f "pcgv2/run_pilot_v2.sh" >/dev/null || { echo 0; return; }
  local p
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do
    ps -o args= -p $p 2>/dev/null | grep -q "pcgv2/" && { echo 0; return; }
  done
  echo 16
}
WMRES=results/teacher_world_model_20261126/wm_full/GPU0_RESERVE_GB
wm_reserve_gb() {   # 수정(11-26 v2, main 지시): 병합 교사 생성 예약량(파일이 있으면 그 GB 를 여유에서 뺀다, 숫자가 아니면 멈춤)
  [ -f $WMRES ] || { echo 0; return; }
  local v; v=$(tr -d ' \n' < $WMRES)
  echo "$v"   # 정수 검사는 호출부(wait_slot)에서 — 명령 치환 안의 exit 는 실행기를 멈추지 못한다
}
wm_used_gb() {   # 수정(11-26 v3, main 지시): GPU0 위 교사 생성 프로세스(명령줄에 teacher_world_model/ 또는 run_wm_full)가 지금 쓰는 메모리(GB)
  local u0; u0=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits | while IFS=, read g p m; do
    g=${g// /}; p=${p// /}; m=${m// /}
    [ "$g" = "$u0" ] || continue
    ps -o args= -p $p 2>/dev/null | grep -qE "teacher_world_model/|run_wm_full" && echo $m
  done | awk '{s+=$1} END{print int(s/1024)}'
}
wait_slot() {   # $1 = 필요 GB
  local need=$1 last=0
  while true; do
    guard
    local f r w; f=$(free_gb); r=$(reserve_gb); w=$(wm_reserve_gb)
    [[ "$w" =~ ^[0-9]+$ ]] || { log "예약 파일 $WMRES 값이 정수가 아님('$w') → 중지"; killall_mine; exit 6; }
    local wu; wu=$(wm_used_gb); w=$(( w > wu ? w - wu : 0 ))   # 수정(v3): 예약 중 아직 안 쓰인 몫만 뺀다(쓰는 몫은 이미 free 에서 빠져 있음)
    if dn_ok && [ "$f" -ge $((need + 10 + r + w)) ]; then log "자리 확보: 여유 ${f} GB ≥ 필요 ${need} + 10 + 예약 ${r} + 교사 예약 미사용분 ${w}(사용 ${wu})"; return 0; fi
    if [ $(( $(date +%s) - last )) -gt 1800 ]; then log "대기: 여유 ${f} GB, 필요 ${need}+10+${r}+교사예약 미사용분 ${w}(사용 ${wu}), DN 전환 중 아님=$(dn_ok && echo 예 || echo 아니오)"; last=$(date +%s); fi
    sleep 120
  done
}
peak_of() {  # $1 pid → 그 프로세스 나무의 GPU0 최대 사용(GB)을 $2 파일에 갱신
  local pid=$1 out=$2 mx=0
  while kill -0 $pid 2>/dev/null; do
    local kids; kids="$pid $(pgrep -P $pid | tr '\n' ' ')"
    local m; m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -v ks=" $kids " -F, '{gsub(/ /,"",$1); if (index(ks," "$1" ")) s+=$2} END{print int(s/1024)}')
    [ "$m" -gt "$mx" ] && { mx=$m; echo $mx > $out; }
    sleep 10
  done
}
log "관문 실행기 시작 (DEVICE_LOST 기준 파일 수 $DL0, 동시 최대 $MAXC)"

# ---------------------------------------------------------------- 1. GPU 실제 자료 시험
if [ ! -f $ROOT/gpu_test.DONE ]; then
  wait_slot 15
  log "GPU 실제 자료 시험 시작"
  HIPAD_DAF_DETERMINISTIC=1 python tools/verify_mapdiff/test_map_diffusion_gpu.py > $ROOT/gpu_test.log 2>&1 \
    || { log "GPU 시험 실패(로그 $ROOT/gpu_test.log) → 중지"; exit 1; }
  touch $ROOT/gpu_test.DONE; log "GPU 시험 통과"
fi
# ---------------------------------------------------------------- 2. 스모크(8 micro-iter = 2 optimizer step, 배치 16)
SM=$ROOT/smoke
if [ ! -f $SM/DONE ]; then
  wait_slot 45
  mkdir -p $SM
  log "스모크 시작"
  python tools/train.py $CFGD/arm_lang.py --no-validate --work-dir $SM --seed 0 \
    --cfg-options runner.max_iters=8 log_config.interval=1 checkpoint_config.interval=100000 > $SM/stdout.log 2>&1 &
  sp=$!; peak_of $sp $SM/peak_gb & wait $sp; rc=$?
  [ $rc -eq 0 ] || { log "스모크 실패 rc=$rc(로그 $SM/stdout.log) → 중지"; exit 1; }
  python - <<'EOF' || { log "스모크 손실 검사 실패 → 중지"; exit 1; }
import json, math, glob
f = sorted(glob.glob("results/nusc_map_lang_diffusion_20261126/smoke/*.log.json"))[-1]
rows = [json.loads(l) for l in open(f) if '"mode": "train"' in l]
assert len(rows) >= 8, len(rows)
for r in rows:
    for k, v in r.items():
        if "loss" in k and isinstance(v, (int, float)):
            assert math.isfinite(v), (k, v)
ks = [k for k in rows[-1] if k.startswith("map_refine_loss")]
assert len(ks) == 6, ks
print("스모크 손실 유한, 정제기 키", ks, "시간", [r["time"] for r in rows[-4:]], "메모리", rows[-1].get("memory"))
EOF
  touch $SM/DONE; log "스모크 통과: 최대 $(cat $SM/peak_gb) GB(nvidia-smi), $(grep -o 'time: [0-9.]*' $SM/stdout.log | tail -3 | tr '\n' ' ')"
fi
NEED=$(( $(cat $SM/peak_gb) + 2 ))
# ---------------------------------------------------------------- 3. 학습·추론·평가
infer_eval() {  # $1 arm $2 seed $3 test cfg $4 출력 이름
  local arm=$1 s=$2 tc=$3 name=$4 wd=$ROOT/train_${1}_s$2
  local ck; ck=$(ls $wd/iter_*.pth | sort -V | tail -1)
  local out=$ROOT/eval_$name
  if [ "$tc" != "configs/nuscenes/v2_teacher/stage1/test_e0_ddp4.py" ]; then
    python - "$ck" <<'EOF' || { log "체크포인트에 정제기 가중치 없음($ck) → 중지"; exit 1; }
import sys, torch
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["state_dict"]
k = "head.onedecoder_head.map_refiner.delta_heads.0.2.weight"
assert k in sd and float(sd[k].abs().sum()) > 0, "정제기 가중치 없음/0"
print("정제기 가중치 확인", sum(1 for x in sd if ".map_refiner." in x), "텐서")
EOF
  fi
  wait_slot 16
  log "추론 $name ($ck, $tc)"
  HIPAD_DAF_DETERMINISTIC=1 python tools/nusc_trainsub_eval.py infer $tc $ck --out $out > $ROOT/infer_$name.log 2>&1 \
    || { log "추론 $name 실패 → 중지"; exit 1; }
  log "평가(CPU) $name 시작"
  ( CUDA_VISIBLE_DEVICES="" python tools/nusc_trainsub_eval.py eval --out $out > $ROOT/evalcpu_$name.log 2>&1 \
      && echo ok > $out/EVAL_DONE || echo fail > $out/EVAL_FAIL ) &
}
QUEUE="lang:0 mask:0 lang:1 mask:1"
declare -A RUNNING=()
reap() {
  for key in "${!RUNNING[@]}"; do
    local p=${RUNNING[$key]}
    kill -0 $p 2>/dev/null && continue
    wait $p; local rc=$?
    local arm=${key%:*} s=${key#*:} wd=$ROOT/train_${key%:*}_s${key#*:}
    unset RUNNING[$key]; unset TP[$key]
    [ $rc -eq 0 ] || { log "학습 $arm s$s 실패 rc=$rc(로그 $wd/stdout.log) → 중지"; killall_mine; exit 1; }
    touch $wd/DONE; log "학습 $arm s$s 끝"
    infer_eval $arm $s $CFGD/test_$arm.py ${arm}_s$s
    if [ "$arm" = lang ] && [ "$s" = 0 ]; then infer_eval lang 0 configs/nuscenes/v2_teacher/stage1/test_e0_ddp4.py lang_s0_norefine; fi
  done
}
for item in $QUEUE; do
  arm=${item%:*}; s=${item#*:}; wd=$ROOT/train_${arm}_s$s
  if [ -f $wd/DONE ]; then log "학습 $arm s$s 이미 끝"; continue; fi
  while [ ${#RUNNING[@]} -ge $MAXC ]; do reap; guard; sleep 60; done
  wait_slot $NEED
  mkdir -p $wd
  log "학습 $arm s$s 시작 → $wd (필요 ${NEED} GB)"
  python tools/train.py $CFGD/arm_$arm.py --no-validate --work-dir $wd --seed $s > $wd/stdout.log 2>&1 &
  RUNNING[$item]=$!; TP[$item]=$!
  [ -z "$T_FIRST" ] && T_FIRST=$(date +%s)
  sleep 420   # 메모리를 다 잡은 뒤 다음 자리를 잰다(수정 11-26 VRAM 최대 활용: 900 → 420 s)
  reap
done
while [ ${#RUNNING[@]} -gt 0 ]; do reap; guard; sleep 60; done
log "학습·추론 끝, CPU 평가 대기"
wait
for n in lang_s0 mask_s0 lang_s1 mask_s1; do
  [ -f $ROOT/eval_$n/EVAL_DONE ] || { log "평가 $n 실패 → 판정 안 함"; exit 1; }
done
while [ ! -f $DNR/eval_off_s0/EVAL_DONE ] || [ ! -f $DNR/eval_off_s1/EVAL_DONE ]; do
  [ -f $DNR/eval_off_s0/EVAL_FAIL ] || [ -f $DNR/eval_off_s1/EVAL_FAIL ] && { log "DN 관문 끔 갈래 평가 실패 → 판정 안 함"; exit 1; }
  log "DN 관문 끔 갈래 평가 대기"; sleep 600
done
python tools/nusc_map_diffusion/decide.py 2>&1 | tee -a $ROOT/run.log
log "관문 끝"
