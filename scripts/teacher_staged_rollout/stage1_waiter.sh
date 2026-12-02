#!/bin/bash
# 수정(2026-12-02): 새 파일 — 개선 교사 3 단 반영 단계 ① 대기·실행기(설계·사전 등록 docs/teacher_staged_rollout_20261202.md).
#   이 원본은 편집용. 실행은 사본(results/teacher_staged_rollout_20261202/stage1_waiter.<시각>.exec.sh)으로 setsid nohup.
#   STOP 파일 results/teacher_staged_rollout_20261202/STOP → 새 작업을 시작하지 않고 끝냄. 잠금 flock(중복 기동 방지).
#   GPU1 절대 안 씀. GPU 는 $GPUS(기본 "0 2 3") 중 여유 메모리 ≥ 필요량일 때만(남의 작업을 밀어내지 않음). GPU0 은 HIPAD_ALLOW_GPU0=1.
#   흐름: A) 교사 군 생성 끝 감시 → 원 판정 도구(judge_tsi / judge_prec, 규칙 무변경) 실행 → 통과 군은 선별 표본 생성을 미리 시작(선택에 영향 없음)
#         → select_arm.py(사전 등록 선택 규칙) → none_pass 면 기록 후 종료(단계 ① 무의미)
#         B) 선택 군 생성 완료 → build_geom(npz·보정) → make_prereg(부록·해시 고정) → 선별 P3·P3b·L1 → stage1_decide.
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor
export OPENBLAS_CORETYPE=SkylakeX OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID HIPAD_ALLOW_GPU0=1 PYTHONPATH=.
RD=results/teacher_staged_rollout_20261202; TSI=results/teacher_spatial_improve_20261202; TR=tools/teacher_staged_rollout
GPUS=${GPUS:-"0 2 3"}; POLL=${POLL:-600}; NSHARD=${NSHARD:-3}
mkdir -p $RD/judge $RD/gen $RD/geom $RD/screens/p3 $RD/screens/p3b $RD/l1
LOG=$RD/waiter.log
log(){ echo "[$(date '+%F %T')] $*" | tee -a $LOG; }
exec 9>$RD/waiter.lock; flock -n 9 || { echo "이미 실행 중"; exit 0; }
stopq(){ [ -f $RD/STOP ] && { log "STOP"; exit 0; }; }
for g in $GPUS; do [ "$g" = "1" ] && { log "GPU1 금지"; exit 2; }; done
free_gb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $1 | awk '{print int($1/1024)}'; }
pick_gpu(){ # $1 = 필요 GB → 가장 여유 많은 GPU 번호(없으면 빈 문자열)
  local best="" bf=0; for g in $GPUS; do f=$(free_gb $g); if [ "$f" -ge "$1" ] && [ "$f" -gt "$bf" ]; then best=$g; bf=$f; fi; done; echo "$best"; }
gen_done(){ grep -q "$2" $1 2>/dev/null; }
declare -A NEED=( [geo]=22 [grpo]=22 [prec]=34 )
declare -A ROWS=( [geo]=$RD/rows_1F.jsonl [grpo]=$RD/rows_1F.jsonl [prec]=$RD/rows_4F.jsonl )
NROWS=$(wc -l < $RD/rows_1F.jsonl)

judge_step(){
  # judge_tsi: geo·grpo 생성 끝난 군이 바뀔 때마다 다시(장면 붓스트랩 시드 고정 → 군별 판정은 다른 군 유무와 무관)
  local have=""; gen_done $TSI/arm_geo/run.log "E 생성 끝" && have="${have}geo"; gen_done $TSI/arm_grpo/run.log "E 생성 끝" && have="${have}grpo"
  if [ -n "$have" ] && [ "$(cat $RD/judge/judge_tsi.arms 2>/dev/null)" != "$have" ]; then
    log "judge_tsi 실행(생성 끝 군: $have)"
    CUDA_VISIBLE_DEVICES="" nice -n 10 python tools/teacher_spatial_improve/judge_tsi.py --out $RD/judge/judge_tsi.json > $RD/judge/judge_tsi.$have.log 2>&1 \
      && echo -n "$have" > $RD/judge/judge_tsi.arms && log "judge_tsi 끝: $(tail -n 1 $RD/judge/judge_tsi.$have.log)" || log "judge_tsi 실패(로그 확인)"
  fi
  if gen_done $TSI/arm_grpo_prec/run.log "E1000 생성 끝" && [ ! -f $RD/judge/judge_prec.json ]; then
    log "judge_prec 실행"
    CUDA_VISIBLE_DEVICES="" nice -n 10 python tools/teacher_spatial_improve/judge_prec.py --out $RD/judge/judge_prec.json > $RD/judge/judge_prec.log 2>&1 \
      && log "judge_prec 끝: $(tail -n 1 $RD/judge/judge_prec.log)" || log "judge_prec 실패(로그 확인)"
  fi
}

geo_feats(){  # GeoPE 군: 선별 영상 기하 특징(별도 폴더에 계산 → 공유 폴더에 없는 파일만 복사, index.json 무변경)
  [ -f $RD/gen/geo_feats.done ] && return 0
  local g=$(pick_gpu 12); [ -z "$g" ] && return 1
  log "GeoPE 기하 특징 사전 계산 GPU$g"
  CUDA_VISIBLE_DEVICES=$g python tools/teacher_spatial_improve/precompute_geo.py --rows $RD/rows_1F.jsonl --out $RD/gen/geo_feats_rollout > $RD/gen/geo_feats.log 2>&1 || { log "기하 특징 실패"; return 1; }
  for c in $RD/gen/geo_feats_rollout/CAM_*; do mkdir -p $TSI/geo_feats/$(basename $c); cp -n $c/*.npy $TSI/geo_feats/$(basename $c)/; done
  touch $RD/gen/geo_feats.done; log "기하 특징 끝"
}

launch_gen(){  # $1 = 군. 샤드마다 여유 GPU 가 있을 때 띄움(재개 가능, pid 파일)
  local arm=$1 k g
  [ "$arm" = "geo" ] && { geo_feats || return 0; }
  for k in $(seq 0 $((NSHARD-1))); do
    local out=$RD/gen/gen_${arm}.s$k.jsonl pf=$RD/gen/gen_${arm}.s$k.pid
    [ -f $RD/gen/gen_${arm}.s$k.done ] && continue
    [ -f $pf ] && kill -0 $(cat $pf) 2>/dev/null && continue
    g=$(pick_gpu ${NEED[$arm]}); [ -z "$g" ] && return 0
    log "생성 시작 $arm 샤드 $k/$NSHARD GPU$g(여유 $(free_gb $g) GB)"
    case $arm in
      grpo) cmd="python tools/teacher_spatial_improve/gen_grpo_eval.py --grpo_run $TSI/arm_grpo/train --rows ${ROWS[$arm]} --out $out --shard $k/$NSHARD --batch 48";;
      prec) cmd="python tools/teacher_spatial_improve/gen_grpo_eval.py --grpo_run $TSI/arm_grpo_prec/train --rows ${ROWS[$arm]} --out $out --shard $k/$NSHARD --batch 32";;
      geo)  cmd="python tools/teacher_spatial_improve/gen_geo_eval.py --run $TSI/arm_geo/train --rows ${ROWS[$arm]} --geo_mode real --out $out --shard $k/$NSHARD --batch 48";;
    esac
    ( CUDA_VISIBLE_DEVICES=$g $cmd >> $RD/gen/gen_${arm}.s$k.log 2>&1 && touch $RD/gen/gen_${arm}.s$k.done || echo "rc=$?" >> $RD/gen/gen_${arm}.s$k.log ) &
    echo $! > $pf; sleep 90
  done
}

gen_complete(){  # $1 = 군 → 합친 파일 행 수 검사
  local arm=$1 k; for k in $(seq 0 $((NSHARD-1))); do [ -f $RD/gen/gen_${arm}.s$k.done ] || return 1; done
  cat $RD/gen/gen_${arm}.s*.jsonl > $RD/gen/gen_${arm}.jsonl
  local n=$(wc -l < $RD/gen/gen_${arm}.jsonl); [ "$n" -eq "$NROWS" ] || { log "생성 행 수 불일치 $arm $n/$NROWS"; return 1; }
}

# ---------- A: 판정·선택 ----------
log "시작(GPUS=$GPUS)"
while :; do
  stopq; judge_step
  for arm in geo grpo prec; do
    python - "$arm" <<'PY' && launch_gen $arm
import json, sys
sys.path.insert(0, "tools/teacher_staged_rollout"); import select_arm as S
st, ok, _ = S.verdict(sys.argv[1]); sys.exit(0 if ok else 1)
PY
  done
  python $TR/select_arm.py > $RD/select_last.log 2>&1 || { log "select_arm 실패"; cat $RD/select_last.log >> $LOG; exit 1; }
  ST=$(python -c "import json;print(json.load(open('$RD/selection.json'))['status'])")
  if [ "$ST" = "none_pass" ]; then log "통과 군 없음 → 단계 ① 무의미, 종료. $(cat $RD/select_last.log)"
    python -c "import json,time;json.dump(dict(time=time.strftime('%F %T'),status='moot_no_teacher_pass',STAGE1_PASS=None),open('$RD/stage1_decision.json','w'),indent=1)"; exit 0; fi
  [ "$ST" = "selected" ] && break
  sleep $POLL
done
ARM=$(python -c "import json;print(json.load(open('$RD/selection.json'))['selected'])"); log "선택 군 = $ARM ($(cat $RD/select_last.log))"
while ! gen_complete $ARM; do stopq; launch_gen $ARM; sleep $POLL; done
log "선택 군 생성 완료 $NROWS 행"

# ---------- B: npz·사전 등록·선별 ----------
G=$RD/geom/teacher_geom_$ARM
[ -f $G.npz ] || nice -n 10 python $TR/build_geom.py --gen $RD/gen/gen_$ARM.jsonl --tokens $RD/token_sets.json:union --out $G --arm $ARM \
  --note "단계 ① 선택 군" >> $RD/build_geom.log 2>&1 || { log "build_geom 실패"; exit 1; }
[ -f $RD/prereg_stage1_addendum.md ] || python $TR/make_prereg.py $ARM $G.npz ${G}_calib.json $RD/gen/gen_$ARM.jsonl >> $LOG 2>&1 || { log "사전 등록 실패"; exit 1; }
log "사전 등록 부록 sha256 $(cut -d' ' -f1 $RD/prereg_stage1_addendum.md.sha256) — 이후 선별 기동"
export TGF_TEACHER_GEOM=$G.npz TGF_TEACHER_CALIB=${G}_calib.json TGF_OUT=$RD/screens ROLL_SUB_PKL=$RD/subset_tclean/nuscenes_infos_train_s4_tclean.pkl
cp -n results/teacher_gauss_future_20261202/prereg.json $RD/screens/; cp -n results/teacher_gauss_future_20261202/p3/class_height.json $RD/screens/p3/
P=$RD/screens/p3; PB=$RD/screens/p3b
evalq(){ while [ $(pgrep -fc "nusc_trainsub_eval.py eval --out $RD/screens") -ge 4 ]; do sleep 60; done
  ( CUDA_VISIBLE_DEVICES="" nice -n 10 python tools/nusc_trainsub_eval.py eval --out $1 > $1/../eval.log 2>&1 && log "평가 끝 $1" || log "평가 실패 $1" ) & }
gfit(){ local g=""; while [ -z "$g" ]; do stopq; g=$(pick_gpu 12); [ -z "$g" ] && sleep 300; done; echo $g; }

l1_chain(){
  local L=$RD/l1 s a g
  export ROLL_KEEP=$RD/token_sets.json:L1
  python $TR/swap_run.py l1filterO results/teacher_splat_diff_20261202/nusc_train $L 0 1 2 >> $L/filterO.log 2>&1 || { log "L1 O 거르기 실패"; return 1; }
  for s in 0 1 2; do for a in T S; do stopq; [ -f $L/${a}_s$s/dump.pt ] && continue; g=$(gfit)
    CUDA_VISIBLE_DEVICES=$g HIPAD_DAF_DETERMINISTIC=1 python $TR/swap_run.py l1dump --seed $s --arm $a --out $L/${a}_s$s --stride 10 --workers 3 > $L/${a}_s$s.log 2>&1 \
      || { log "L1 덤프 실패 $a s$s"; return 1; }; done; done
  CUDA_VISIBLE_DEVICES="" python $TR/swap_run.py l1score --root $L --arms O T S > $L/score.log 2>&1 && log "L1 채점 끝 $(tail -n 1 $L/score.log | cut -c1-300)" || log "L1 채점 실패"
}

p3_chain(){
  local s a RDs g
  for s in 0 1 2; do
    while ! RDs=$(python $TR/token_sets.py res $s 2>/dev/null | tail -n 1) || [ ! -d "$RDs" ]; do stopq; log "학생 B s$s 예측 대기"; sleep 900; done
    [ -d $P/Bs${s}_base/eval_dir ] || { python $TR/swap_run.py p3 base $RDs Bs$s >> $P/base.log 2>&1 && evalq $P/Bs${s}_base/eval_dir; }
    for a in T S O; do [ -f $P/Bs${s}_$a/feat.npz ] || CUDA_VISIBLE_DEVICES="" nice -n 10 python $TR/swap_run.py p3 feat $RDs Bs$s $a > $P/feat_Bs${s}_$a.log 2>&1 || { log "P3 feat 실패 s$s $a"; return 1; }; done
    for a in T S O; do stopq; g=$(gfit); CUDA_VISIBLE_DEVICES=$g python $TR/swap_run.py p3 fit $RDs Bs$s $a $s > $P/fit_Bs${s}_$a.log 2>&1 || { log "P3 fit 실패 s$s $a"; return 1; }; evalq $P/Bs${s}_$a/eval_dir
      g=$(gfit); CUDA_VISIBLE_DEVICES=$g python $TR/swap_run.py p3b fit $RDs Bs$s $a $s > $PB/fit_Bs${s}_$a.log 2>&1 || { log "P3b fit 실패 s$s $a"; return 1; }; evalq $PB/Bs${s}_$a/eval_dir; done
  done
  wait
  CUDA_VISIBLE_DEVICES="" python tools/teacher_gauss_future/p3_screen.py > $RD/screens/p3_screen.log 2>&1; log "P3 판정 $(grep -o '"PASS": [a-z]*' $RD/screens/screen_p3.json)"
  CUDA_VISIBLE_DEVICES="" python tools/teacher_gauss_future/p3b_screen.py > $RD/screens/p3b_screen.log 2>&1; log "P3b 판정 $(grep -o '"PASS": [a-z]*' $RD/screens/screen_p3b.json)"
}

( l1_chain ) & L1PID=$!
p3_chain
wait $L1PID
python $TR/stage1_decide.py >> $LOG 2>&1; log "단계 ① 결정: $(cat $RD/stage1_decision.json | tr -d '\n' | cut -c1-400)"
log DONE
