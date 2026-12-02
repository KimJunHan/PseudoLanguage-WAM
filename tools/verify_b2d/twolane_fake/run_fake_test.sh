#!/bin/bash
# 수정(2026-12-01): 새 파일 — 두 줄 대기열(scripts/b2d/b2d_agent_fix_twolane_20261201.py) CPU 끝-끝 시험. 임시 폴더에서 가짜 원·후속 대기열·base r1 실행기·
#   MeanFlow 로그·실행기·스모크로 넘겨받기(경로 T) → GPU1·GPU3 두 줄 → 중간 판정(a 탈락) → 판정 v2(ac 채택) → 220 두 폴드 → 220 중간 판정까지.
set -u
H=$(cd "$(dirname "$0")" && pwd); R=/home1/irteam/data-vol1/src/HiP-AD_refactor
P=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
W=$(mktemp -d -t twolane_fake_XXXX); C=$W/C; E=$W/E; mkdir -p $C $E
ln -s $R/evaluation/b2d_grpo_full_s0_b2d220_foldA $E/; ln -s $R/evaluation/b2d_grpo_full_s0_b2d220_foldB $E/
mkdir -p $C/train_cuts_prio $C/b2d220_interleaved $C/train_cuts
cp $R/results/b2d_agent_fix_20261130/train_cuts_prio/cuts_all.xml $C/train_cuts_prio/
cp $R/results/b2d_agent_fix_20261130/train_cuts/cuts_all.xml $C/train_cuts/
cp $R/results/b2d_agent_fix_20261130/b2d220_interleaved/*.xml $C/b2d220_interleaved/
touch $C/queue.log
# 가짜 base r1 실행기(교사 = sleep 프로세스) + 원 대기열 + 후속 대기열 — 실제 스크립트의 STOP·잠금 규칙을 그대로 흉내
sleep 997 & TPID=$!
echo "[x] 교사 서버 기동 pid=pgid $TPID (GPU1 …)" > $C/runner_b2d_agentfix_sel_base_r1.log
cat > $W/orig.sh <<EOS
exec 6>"$C/.queue.lock"; flock -n 6 || exit 1
lane1() {
  while [ ! -f $E/b2d_agentfix_sel_base_r1/custom_cuts_all/DONE ]; do sleep 0.2; done
  echo "[\$(date '+%F %T')] [GPU1] b2d_agentfix_sel_base_r1 rc=0 (로그)" >> $C/queue.log
  # run_one(ac r1): gpu_clear 통과 → STOP 확인
  [ -f "$C/STOP" ] && return 6
  echo "[\$(date '+%F %T')] [GPU1] b2d_agentfix_sel_ac_r1 시작(config …)" >> $C/queue.log
  while [ ! -f "$C/STOP" ]; do sleep 0.5; done; echo "[\$(date '+%F %T')] [GPU1] b2d_agentfix_sel_ac_r1 rc=6 (로그)" >> $C/queue.log; return 6
}
lane1 & P1=\$!; wait \$P1; r1=\$?
echo "[\$(date '+%F %T')] 선택 실행 끝: GPU1 줄 rc \$r1" >> $C/queue.log; exit 1
EOS
bash $W/orig.sh & OPID=$!
sleep 0.5
cat > $W/follow.sh <<EOS
while kill -0 $OPID 2>/dev/null; do [ -f "$C/STOP" ] && { echo "[\$(date '+%F %T')] [후속 GPU1] STOP — 종료" >> $C/queue.log; exit 6; }; sleep 1; done
exec 6>"$C/.queue.lock"; flock -n 6 || { echo "[후속 GPU1] 잠금 못 잡음 — 종료" >> $C/queue.log; exit 1; }
echo "[후속 GPU1] 잠금 획득 — (여기서 실행을 시작했다면 시험 실패)" >> $C/queue.log; exit 0
EOS
bash $W/follow.sh & FPID=$!
echo "" > $W/mf.log
export TWOLANE_C=$C TWOLANE_EVAL=$E ORIG_PID=$OPID FOLLOW_PID=$FPID MF_LOG=$W/mf.log TWOLANE_FAKE=1 TWOLANE_POLL=1
export TWOLANE_SEL_RUNNER=$W/fake_runner.sh TWOLANE_FAST_RUNNER=$W/fake_runner220.sh TWOLANE_SMOKE=$W/fake_smoke.sh TWOLANE_PY=$P
export AGENTFIX_EVAL_ROOT=$E AGENTFIX_CTRL_ROOT=$C AGENTFIX_OUT=$C/selection_verdict.json
SCEN=${SCEN:-1}   # 1: a 탈락 → ac 채택 → 220 계속 / 2: ac 탈락 → a 채택 → 220 중간 판정 중단
if [ "$SCEN" = 1 ]; then export FAKE_DS_base=70 FAKE_DS_a=60 FAKE_DS_ac=85 FAKE_DS_ac_220=95; else export FAKE_DS_base=70 FAKE_DS_a=85 FAKE_DS_ac=60 FAKE_DS_a_220=40; fi
export FAKE_STEP_S=${FAKE_STEP_S:-0.2}
export FAKE_DS_official=${FAKE_DS_official:-88} TWOLANE_DIAG_RUNNER=$W/fake_runner_diag.sh DIAG_OUT_DIR=$C/diag   # 수정(2026-12-01 오후): 공식 체크포인트 진단(GPU3 먼저)
printf '#!/bin/bash\nexec %s %s\n' "$P" "$H/fake_runner.py" > $W/fake_runner.sh; cp $W/fake_runner.sh $W/fake_runner220.sh; cp $W/fake_runner.sh $W/fake_runner_diag.sh
printf '#!/bin/bash\nmkdir -p "$2"; echo "{\\"pass_\\": true}" > "$2/compare.json"; echo 가짜 스모크 통과; exit 0\n' > $W/fake_smoke.sh
# 시나리오: 3 s 뒤 base r1 조각 8 개 완료 줄 → 2 s 뒤 교사 소멸(마지막 STOP 확인 지남) → 1 s 뒤 DONE(집계) ; 6 s 뒤 MeanFlow 끝
( sleep 3; for k in 0 1 2 3 4 5 6 7; do echo "[x] [s$k] 완료" >> $C/runner_b2d_agentfix_sel_base_r1.log; done
  # base r1 기록(48 경로, DS 70) — 중간 판정·판정의 base
  TWOLANE_EVAL=$E RUN_NAME=b2d_agentfix_sel_base_r1 ROUTE_SET=$C/train_cuts/cuts_all.xml NUM_SPLITS=8 CTRL_DIR=$W/none GPU=1 FAKE_STEP_S=0 $P $H/fake_runner.py > /dev/null
  rm -f $E/b2d_agentfix_sel_base_r1/custom_cuts_all/DONE
  sleep 2; kill $TPID; sleep 1; echo fake > $E/b2d_agentfix_sel_base_r1/custom_cuts_all/DONE ) &
( sleep 6; echo "=== MeanFlow 관문 G1 끝 — x" >> $W/mf.log ) &
timeout 900 $P $R/scripts/b2d/b2d_agent_fix_twolane_20261201.py > $W/twolane.out 2>&1; rc=$?
echo "두 줄 rc $rc (작업 폴더 $W)"
grep -E "두 줄|후속|GPU1\]" $C/queue.log | cut -c1-230
echo "--- 확인"
ok=1
grep -q "경로 T: GPU1 넘겨받음" $C/queue.log || { echo "FAIL 경로 T"; ok=0; }
grep -q "\[후속 GPU1\] STOP — 종료" $C/queue.log || { echo "FAIL 후속 대기열 STOP 종료"; ok=0; }
grep -q "잠금 획득 — (여기서" $C/queue.log && { echo "FAIL 후속 대기열이 잠금을 잡음"; ok=0; }
grep -q "b2d_agentfix_sel_ac_r1 시작(config …)" $C/queue.log && { echo "FAIL 원 대기열이 ac r1 을 시작(신호를 놓침)"; ok=0; }
[ -f $C/STOP ] && { echo "FAIL STOP 남음"; ok=0; }
if [ "$SCEN" = 1 ]; then
grep -q "중간 판정(선택) a: drop" $C/queue.log || { echo "FAIL a 탈락"; ok=0; }
grep -q "중간 판정(선택) ac: continue" $C/queue.log || { echo "FAIL ac 계속"; ok=0; }
[ -f $E/b2d_agentfix_sel_a_r2/custom_cuts_all/DONE ] && { echo "FAIL 탈락 a r2 가 돌았음"; ok=0; }
grep -q "\[GPU3\] b2d_agentfix_sel" $C/queue.log || { echo "FAIL GPU3 줄 미사용"; ok=0; }
grep -q "판정: 채택 ac" $C/queue.log || { echo "FAIL ac 채택"; ok=0; }
grep -q "\[GPU1\] b2d_agentfix_ac_b2d220_foldA 시작" $C/queue.log && grep -q "\[GPU3\] b2d_agentfix_ac_b2d220_foldB 시작" $C/queue.log || { echo "FAIL 220 두 폴드 GPU1·3"; ok=0; }
grep -q "중간 판정(220) ac: continue" $C/queue.log || { echo "FAIL 220 중간 판정"; ok=0; }
else
grep -q "중간 판정(선택) ac: drop" $C/queue.log || { echo "FAIL ac 탈락"; ok=0; }
grep -q "판정: 채택 a " $C/queue.log || { echo "FAIL a 채택"; ok=0; }
grep -q "중간 판정(220) a: stop" $C/queue.log || { echo "FAIL 220 중간 판정 중단"; ok=0; }
[ -f $E/b2d_agentfix_a_b2d220_foldA/custom_bench2drive220_interleaved_20261201/DONE ] && { echo "FAIL 중단됐어야 할 220 폴드 A 완료"; ok=0; }
fi
# 수정(2026-12-01 오후): 공식 진단이 GPU3 에서 선택 실행보다 먼저, 두 반복, 판정 기록
d1=$(grep -n "\[GPU3\] b2d_hipad_official_diag48_v2_off0_r1 시작" $C/queue.log | head -1 | cut -d: -f1)
d2=$(grep -n "\[GPU3\] b2d_hipad_official_diag48_v2_off0_r2 rc=0" $C/queue.log | head -1 | cut -d: -f1)
s3=$(grep -n "\[GPU3\] b2d_agentfix_sel" $C/queue.log | head -1 | cut -d: -f1)
[ -n "$d1" ] && [ -n "$d2" ] && { [ -z "$s3" ] || [ "$s3" -gt "$d2" ]; } || { echo "FAIL 진단이 GPU3 선택 실행보다 먼저가 아님 ($d1 $d2 $s3)"; ok=0; }
grep -q "공식 체크포인트 진단(V2 오프셋 0) 판정 rc 0" $C/queue.log && [ -f $C/diag/verdict_v2_off0.json ] || { echo "FAIL 진단 판정"; ok=0; }
grep -q "b2d_hipad_official.*GPU1\|\[GPU1\] b2d_hipad_official" $C/queue.log && { echo "FAIL 진단이 GPU1 에서 돎"; ok=0; }
grep -E "GPU[02]\]" $C/queue.log && { echo "FAIL GPU0/2 사용"; ok=0; }
kill $OPID $FPID 2>/dev/null; pkill -P $OPID 2>/dev/null
[ $ok = 1 ] && echo "ALL PASS" || echo "SOME FAIL"
