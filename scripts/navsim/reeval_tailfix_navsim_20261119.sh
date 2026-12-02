#!/bin/bash
# 수정(2026-11-19): 새 파일 — NAVSIM 최종 모델(안전 GRPO final_ema 시드 s)을 교사 캐시 tailfix 루트(샤드 끝 짧은 배치 표본을 배치 16 으로
#   재생성한 overlay, docs/teacher_cache_tailfix_navsim_nusc_20261119.md §4)로 다시 평가한다. 사용자 지시(11-19 15:2x) "추가로 진행돼야 하는
#   부분은 VRAM 더 사용해서 진행" → 같은 문서 §4.3 의 네 항목을 시드 하나·GPU 하나에서 순서대로 돈다(기존 결과 폴더·체인·config 무수정):
#     1) navtest 기본  : HIPAD_DAF_DETERMINISTIC=1 run_eval <tailfix navtest config> ckpt EV/full_s{s}_tailfix20261119 cudnn_benchmark=False
#                        → tools/navsim/run_navsim_eval_cpu8.sh (체인 grpo_navsim_safe_20261116.sh 의 평가 명령과 같음, config 만 tailfix)
#     2) navhard 기본  : NAVHARD_CACHE=data/navsim/laq_cache_navhard_tailfix_20261119 scripts/navsim/run_navhard_infer_det_20261112.sh
#                        <원본 navtest config> ckpt EV/full_s{s}_navhard_tailfix20261119 (그 스크립트가 --cache_root 로 navhard config 를 OUT 에 만들고 채점까지)
#     3) navtest 안전 필터 : dump_eval_split.py <tailfix navtest config> ckpt --ref-pred (1)/navsim_pred.pkl (전 token 비트 일치 단언)
#                        → apply_split.py(그 시드의 기존 navtrain 헤드·규칙, 선택 없음) → 같은 채점 → EV/full_s{s}_tailfix20261119_safetyfilter
#     4) navhard 안전 필터 : dump_eval_split.py (2)/navhard_test_cfg.py ckpt --ref-pred (2)/navsim_pred.pkl → apply_split → navhard 채점
#                        → EV/full_s{s}_navhard_tailfix20261119_safetyfilter
#   결과 폴더마다 teacher_cache_provenance.json(캐시 루트 실경로, overlay manifest·README sha256). 단계는 표식(.infer_done 등)으로 재개하고
#   실패하면 멈춘다(건너뛰기 없음). 헤드는 시드 0·1 만 있다(시드 2 는 HEADS_DIR 로 지정, 없으면 1)·2) 뒤 [중단]).
#   GPU: 0(공용, HIPAD_ALLOW_GPU0=1) 또는 3(NAVSIM). GPU1·2 는 쓰지 않는다(CLAUDE.md 배정).
#   사용: mkdir -p results/reeval_tailfix_navsim_20261119 && setsid nohup bash scripts/navsim/reeval_tailfix_navsim_20261119.sh <seed 0|1|2> <gpu 0|3> \
#           > results/reeval_tailfix_navsim_20261119/s<seed>.nohup.log 2>&1 < /dev/null &
set -uo pipefail
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
SEED=${1:?seed 0|1|2}; GPU=${2:?gpu 0|3}
case "$SEED" in 0|1|2) ;; *) echo "seed 는 0|1|2"; exit 1;; esac
case "$GPU" in 0) export HIPAD_ALLOW_GPU0=1;; 3) export HEADROOM_ALLOW_GPU=3;; *) echo "gpu 는 0 또는 3 만(GPU1·2 금지)"; exit 1;; esac
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || { echo "hipad_env.sh source 실패"; exit 1; }
source scripts/common.sh          # run_eval·log·die·PY (CUDA_VISIBLE_DEVICES 는 위에서 정함)
check_gpu 0
export HIPAD_DAF_DETERMINISTIC=1  # 최종 평가 규약(결정적 deformable aggregation). run_eval·navhard·dump_eval_split 모두 이 값을 본다

W=results/reeval_tailfix_navsim_20261119; mkdir -p $W
L=$W/s${SEED}_gpu${GPU}.log
log() { echo "[$(date '+%F %T')] [tailfix s$SEED g$GPU] $*" | tee -a "$L"; }
die() { log "[중단] $*"; echo "REEVAL_TAILFIX_FAILED s$SEED" >> "$L"; exit 1; }

EV=evaluation/grpo_navsim_safe_20261116
CK=results/grpo_navsim_safe_20261116/runs/full_s${SEED}/final_ema.pth
TCFG_ORIG=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py
TCFG_FIX=configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32_tailfix_20261119.py
ROOT_NT=data/navsim/laq_cache_tailfix_20261119
ROOT_NH=data/navsim/laq_cache_navhard_tailfix_20261119
OVL=results/teacher_cache_tailfix_20261119
INFOS_NT=data/infos/navsim_20261019/navsim_navtest.pkl
INFOS_NH=data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl
NAVHARD_SH=scripts/navsim/run_navhard_infer_det_20261112.sh
SS=tools/navsim/safety_scorer
case "$SEED" in 0) HEADS_DIR=${HEADS_DIR:-results/navsim_safety_scorer_safe_20261117};; 1) HEADS_DIR=${HEADS_DIR:-results/navsim_safety_scorer_safe_s1_20261117};; *) HEADS_DIR=${HEADS_DIR:-};; esac

O_NT=$EV/full_s${SEED}_tailfix20261119
O_NH=$EV/full_s${SEED}_navhard_tailfix20261119
O_NTF=${O_NT}_safetyfilter
O_NHF=${O_NH}_safetyfilter

for f in "$CK" "$TCFG_ORIG" "$TCFG_FIX" "$INFOS_NT" "$INFOS_NH" "$NAVHARD_SH" $ROOT_NT/TAILFIX_README.json $ROOT_NH/TAILFIX_README.json \
         $OVL/navsim_navtest/manifest_teacher_A.json $OVL/navsim_navtest/manifest_teacher_B.json \
         $OVL/navsim_navhard/manifest_teacher_A.json $OVL/navsim_navhard/manifest_teacher_B.json $OVL/navsim_navhard/copy_overlay_manifest.json; do
    [ -e "$f" ] || die "없음: $f"
done
# tailfix config 가 실제로 tailfix 루트를 가리키는지(문서 §4.2) — 문자열 확인
grep -q "laq_cache_tailfix_20261119" "$TCFG_FIX" || die "$TCFG_FIX 가 tailfix 루트를 참조하지 않는다"
grep -q "laq_cache_tailfix_20261119" "$TCFG_ORIG" && die "$TCFG_ORIG(원본 config)에 tailfix 루트가 들어 있다 — 잘못된 파일"

provenance() {  # $1 out dir, $2 split(navtest|navhard), $3 config
    local out=$1 sp=$2 cfg=$3
    CUDA_VISIBLE_DEVICES="" $PY - "$out" "$sp" "$cfg" "$ROOT_NT" "$ROOT_NH" "$OVL" <<'PY' || die "provenance 기록 실패: $out"
import hashlib, json, os, sys
out, sp, cfg, rnt, rnh, ovl = sys.argv[1:7]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
root = rnt if sp == "navtest" else rnh
od = os.path.join(ovl, "navsim_navtest" if sp == "navtest" else "navsim_navhard")
names = ["manifest_teacher_A.json", "manifest_teacher_B.json"] + (["copy_overlay_manifest.json"] if sp == "navhard" else [])
json.dump(dict(split=sp, test_cfg=cfg, teacher_cache_root=os.path.realpath(root),
               tailfix_readme_sha256=sha(os.path.join(root, "TAILFIX_README.json")),
               overlay_manifest_sha256={n: sha(os.path.join(od, n)) for n in names}),
          open(os.path.join(out, "teacher_cache_provenance.json"), "w"), indent=1)
PY
}

log "=== 시작: seed $SEED GPU $GPU ckpt $CK"
# 1) navtest 기본
mkdir -p "$O_NT"
if [ ! -f "$O_NT/.infer_done" ]; then
    # 체인과 같은 엄격 적재 검사(tools/test.py 의 load_checkpoint 는 strict 가 아님)
    CUDA_VISIBLE_DEVICES="" $PY tools/navsim/grpo/check_load.py --config "$TCFG_FIX" --ckpt "$CK" > "$O_NT/check_load.log" 2>&1 \
        || die "$CK 가 $TCFG_FIX 모델에 엄격 적재되지 않는다($O_NT/check_load.log)"
    run_eval "$TCFG_FIX" "$CK" "$O_NT" cudnn_benchmark=False >> "$L" 2>&1 || die "navtest 추론 실패 ($O_NT)"
    [ -f "$O_NT/navsim_pred.pkl" ] || die "$O_NT/navsim_pred.pkl 없음"
    provenance "$O_NT" navtest "$TCFG_FIX"; touch "$O_NT/.infer_done"
fi
if [ ! -f "$O_NT/.epdms_done" ]; then
    log "navtest EPDMS 채점(워커 8) → $O_NT/epdms"
    ( source scripts/navsim/navsim_env.sh && bash tools/navsim/run_navsim_eval_cpu8.sh "$O_NT/navsim_pred.pkl" "$O_NT/epdms" "$INFOS_NT" ) > "$O_NT/score.log" 2>&1 \
        || die "navtest EPDMS 실패 ($O_NT/score.log)"
    touch "$O_NT/.epdms_done"
fi
log "1) navtest 기본 완료 → $O_NT/epdms"

# 2) navhard 기본 (스크립트가 --verify 캐시 검증 → navhard config 생성 → 추론 → 채점)
mkdir -p "$O_NH"
if [ ! -f "$O_NH/.navhard_done" ]; then
    NAVHARD_CACHE=$ROOT_NH bash "$NAVHARD_SH" "$TCFG_ORIG" "$CK" "$O_NH" >> "$L" 2>&1 || die "navhard 실패 ($O_NH)"
    [ -f "$O_NH/navsim_pred.pkl" ] && [ -f "$O_NH/navhard_test_cfg.py" ] && [ -f "$O_NH/epdms/navhard_epdms.txt" ] || die "$O_NH 산출물 누락"
    grep -q "laq_cache_navhard_tailfix_20261119" "$O_NH/navhard_test_cfg.py" || die "$O_NH/navhard_test_cfg.py 가 tailfix navhard 루트를 참조하지 않는다"
    provenance "$O_NH" navhard "$O_NH/navhard_test_cfg.py"; touch "$O_NH/.navhard_done"
fi
log "2) navhard 기본 완료: $(grep -E "combined|two-stage" "$O_NH/epdms/navhard_epdms.txt" | head -1)"

[ -n "$HEADS_DIR" ] || { log "시드 $SEED: 안전 판정 헤드 폴더(HEADS_DIR) 없음 — 1)·2) 까지만 완료(계획된 중지)"; echo "REEVAL_TAILFIX_PARTIAL s$SEED" >> "$L"; exit 2; }
# 수정(2026-11-20): 시드 2 헤드 폴더(results/navsim_safety_scorer_safe_s2_20261118)는 규칙 파일이 rule_applied.json(시드 2 체인 run_navsim_seed2_20261118.sh 가
#   규칙 A·tau 0.2·delta 0.1 을 고정 적용, rule_search_chosen_report.json 은 보고 전용) 이고 시드 0·1 은 rule_chosen.json 이다. 체인이 실제 적용한 파일을 그대로 쓴다.
RULE_JSON=${RULE_JSON:-$HEADS_DIR/rule_chosen.json}; [ -f "$RULE_JSON" ] || RULE_JSON=$HEADS_DIR/rule_applied.json
for f in "$HEADS_DIR/heads_x/heads.pt" "$RULE_JSON" "$HEADS_DIR/heldout_0_5000"; do [ -e "$f" ] || die "없음: $f"; done

filter_job() {  # $1 split  $2 cfg  $3 기본 결과 폴더  $4 출력 폴더
    local sp=$1 cfg=$2 base=$3 new=$4
    local dump=$W/${sp}_s${SEED}_tailfix_dump   # 수정(2026-11-19 20:1x): 같은 local 줄에서는 ${sp} 가 대입 전에 확장되어 set -u 로 "sp: unbound variable"(시드 1 이 2) 뒤 중단)
    mkdir -p "$new"
    if [ ! -f "$dump/DONE" ]; then
        [ -d "$dump" ] && [ -n "$(ls -A "$dump")" ] && die "$dump 가 미완성 상태(DONE 없음, 비어 있지 않음) — 손으로 지운 뒤 재실행"
        $PY $SS/dump_eval_split.py "$cfg" "$CK" --ref-pred "$base/navsim_pred.pkl" --out "$dump" --workers 6 > "$W/${sp}_s${SEED}_dump.log" 2>&1
        [ -f "$dump/DONE" ] || die "$sp 필터 덤프 실패(기준 pred 와 비트 불일치 포함 — $W/${sp}_s${SEED}_dump.log)"
    fi
    if [ ! -f "$new/navsim_pred.pkl" ]; then
        CUDA_VISIBLE_DEVICES="" $PY $SS/apply_split.py --modes-dir "$dump" --ref-pred "$base/navsim_pred.pkl" \
            --heads "$HEADS_DIR/heads_x/heads.pt" --rule-json "$RULE_JSON" --out-dir "$new" \
            --compare-dir "$HEADS_DIR/heldout_0_5000" > "$W/${sp}_s${SEED}_apply.log" 2>&1 || die "$sp 필터 적용 실패"
        [ -f "$new/navsim_pred.pkl" ] || die "$new/navsim_pred.pkl 없음"
    fi
    cp "$base/teacher_cache_provenance.json" "$new/teacher_cache_provenance.json" || die "provenance 복사 실패: $new"
    if [ ! -f "$new/.epdms_done" ]; then
        if [ "$sp" = navtest ]; then
            ( source scripts/navsim/navsim_env.sh && bash tools/navsim/run_navsim_eval_cpu8.sh "$new/navsim_pred.pkl" "$new/epdms" "$INFOS_NT" ) > "$new/score.log" 2>&1 || die "$sp 필터 채점 실패"
        else
            bash scripts/navsim/run_navhard_eval_cpu8.sh "$new/navsim_pred.pkl" "$new/epdms" "$INFOS_NH" > "$new/score.log" 2>&1 || die "$sp 필터 채점 실패"
        fi
        touch "$new/.epdms_done"
    fi
}
# 3) navtest 안전 필터, 4) navhard 안전 필터
filter_job navtest "$TCFG_FIX" "$O_NT" "$O_NTF"; log "3) navtest 안전 필터 완료 → $O_NTF/epdms"
filter_job navhard "$O_NH/navhard_test_cfg.py" "$O_NH" "$O_NHF"; log "4) navhard 안전 필터 완료 → $O_NHF/epdms"
log "=== 완료: seed $SEED — $O_NT $O_NH $O_NTF $O_NHF"
echo "REEVAL_TAILFIX_DONE s$SEED" >> "$L"
