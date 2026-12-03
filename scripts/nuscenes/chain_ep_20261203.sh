#!/bin/bash
# 수정(2026-12-03): 자차 속도 지름길 수정(EP) nuScenes 본 실행 체인(새 파일). 사전 등록 docs/ego_shortcut_fix_prereg_20261203.md(§2, 부록 1).
#   0) EP 캐시 생성 두 프로세스(교사 A·B, results/ego_shortcut_20261203/run_ep_cache.sh)가 끝나기를 기다린 뒤 DONE 줄 확인 + --verify(CPU)
#   1) 2단계 configs/nuscenes/v2_teacher/stage2/train_e3_nuim_ep.py → results/$S2 (35,160 iter, 1단계 EMA 에서 시작 — 공식 가중치 아님)
#   2) EMA 변환(평가 config) 3) MCMC SFT 시드 0·1·2(.../mcmc_sft_ep/sft_mcmc_ep.py, 7,032 iter) → EMA 변환
#   4) val 1 회 평가(장면 경계 초기화 규약 test_e3_nuim_scenereset.py, 기준 배포 splat 설정 그대로 = 새 선택 없음, 결정적 커널)
#      → results/ego_shortcut_20261203/ep_eval/eval_ep_s<s>_dep (기준선 = results/rebaseline_scenereset_20261203/eval_m<s>_dep)
#   M1(반사실 복사 비율)은 체인 밖에서 시드 0 EMA 로 잰다.
#   GPU: 0/2/3 중 여유 메모리가 필요량 이상인 첫 GPU(GPU1 금지 — B2D CARLA). GPU0 은 HIPAD_ALLOW_GPU0=1.
#   사용(실행 중 편집 금지 → 사본으로): cp scripts/nuscenes/chain_ep_20261203.sh results/ego_shortcut_20261203/chain_ep.run_<시각>.sh
#     setsid nohup bash results/ego_shortcut_20261203/chain_ep.run_<시각>.sh > results/ego_shortcut_20261203/chain_ep.log 2>&1 < /dev/null &
#   끝난 단계는 건너뛰고(재개), 실패하면 멈춘다(건너뛰기·무시 없음).
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
source scripts/common.sh
set -e
set -o pipefail

R=results/ego_shortcut_20261203
S2TR=configs/nuscenes/v2_teacher/stage2/train_e3_nuim_ep.py
S3TR=configs/nuscenes/v2_teacher/stage2/mcmc_sft_ep/sft_mcmc_ep.py
TE=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
TESR=configs/nuscenes/v2_teacher/stage2/test_e3_nuim_scenereset.py
S2=hipad_nusc_laq_v2_teacher_stage2_e3_nuim_ep
S3=hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_ep
IT2=35160; IT3=7032
SEEDS=${SEEDS:-"0 1 2"}
NEED2=${NEED2:-36}; NEED3=${NEED3:-24}; NEEDE=${NEEDE:-24}   # GiB(2단계 30 + 여유, SFT 스모크 18.7 + 여유)

exec 7>"$R/.chain_ep.lock"; flock -n 7 || die "EP 체인이 이미 실행 중"
log "=== EP 체인 시작: 시드 [$SEEDS] ==="

for f in $S2TR $S3TR $TE $TESR results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth tools/ema_to_ckpt.py tools/eval_nusc_planning.py; do
    [ -f "$f" ] || die "없음: $f"
done
$PY - "$S2TR" "$S3TR" "$S2" "$IT2" <<'PYEOF' || die "config 연결 검사 실패"
import sys
from mmcv import Config
f2, f3, S2, IT2 = sys.argv[1:]
s2, s3 = Config.fromfile(f2), Config.fromfile(f3)
for c in (s2, s3):
    t = [p for p in c.data.train.pipeline if p["type"].startswith("LoadTeacherCache")]
    assert len(t) == 1 and t[0]["type"] == "LoadTeacherCacheNuscEP", t
    assert all(p["type"] != "LoadTeacherCacheNuscEP" for p in c.data.test.pipeline)
assert s2.load_from.lstrip("./") == "results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth", s2.load_from
assert s2.runner.max_iters == int(IT2)
assert s3.load_from == f"./results/{S2}/iter_{IT2}_ema.pth", s3.load_from
assert s3.runner.max_iters == 7032
print("[OK] config 연결")
PYEOF
[ "${CHAIN_DRYRUN:-0}" = 1 ] && { log "CHAIN_DRYRUN=1 — 사전 검사 통과, 종료"; exit 0; }

pick_gpu() {   # pick_gpu <필요 GiB> → CUDA_VISIBLE_DEVICES 설정(0/2/3 중 첫 여유 GPU, 없으면 10분 대기)
    local need=$1 g free
    while : ; do
        for g in 3 2 0; do
            free=$(( $(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | head -1) / 1024 ))
            if [ "$free" -ge "$need" ]; then
                export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g
                if [ $g = 0 ]; then export HIPAD_ALLOW_GPU0=1; else unset HIPAD_ALLOW_GPU0; fi
                log "GPU$g 여유 ${free} GiB ≥ ${need} GiB → 사용"; return 0
            fi
        done
        log "GPU 0/2/3 모두 여유 < ${need} GiB → 10분 뒤 다시 확인"; sleep 600
    done
}
ema_convert() { [ -f "$1/iter_$2_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$1" "$2" --config "$TE" || die "EMA 변환 실패: $1 $2"; }

# ---- 0) EP 캐시 ----
while pgrep -f "tools/ego_shortcut/extract_teacher_cache_ep.py --teacher" > /dev/null; do log "EP 캐시 생성 진행 중 → 10분 뒤 다시 확인"; sleep 600; done
for T in A B; do grep -q "^DONE teacher_$T" $R/ep_cache_$T.log || die "EP 캐시 교사 $T 가 DONE 없이 끝났다($R/ep_cache_$T.log) — 원인 확인 후 재기동"; done
if [ ! -f $R/ep_cache_verify.ok ]; then
    CUDA_VISIBLE_DEVICES="" $PY tools/ego_shortcut/verify_ep_cache.py --verify --data_dir data/vla_teacher/v2 2>&1 | tee $R/ep_cache_verify.log \
        || die "EP 캐시 검증 실패"
    grep -q "\[verify\] OK" $R/ep_cache_verify.log || die "EP 캐시 검증 OK 줄 없음"
    touch $R/ep_cache_verify.ok
fi

# ---- 1)~2) 2단계 ----
wd=results/$S2
if [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ]; then log "2단계 이미 완료"; else
    pick_gpu $NEED2
    run_train $S2TR "$wd" || die "2단계 학습 실패"
    [ -f "$wd/iter_$IT2.pth" ] && [ -f "$wd/ema_iter_$IT2.pth" ] || die "2단계 체크포인트 없음"
fi
ema_convert "$wd" $IT2

# ---- 3)~4) SFT 시드별 + val 1 회 ----
mkdir -p $R/ep_eval
for s in $SEEDS; do
    wd=results/${S3}_s$s
    if [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ]; then log "SFT 시드 $s 이미 완료"; else
        pick_gpu $NEED3
        run_train $S3TR "$wd" --seed "$s" || die "SFT 시드 $s 실패"
        [ -f "$wd/iter_$IT3.pth" ] && [ -f "$wd/ema_iter_$IT3.pth" ] || die "SFT 시드 $s 체크포인트 없음"
    fi
    ema_convert "$wd" $IT3
    out=$R/ep_eval/eval_ep_s${s}_dep
    [ -f "$out/planning_nusc.json" ] && continue
    read -r -a SELOPT < results/eval_prevfinal_m${s}_ema_det_sel/splat_rescore_trainsel/cfg_options.txt
    pick_gpu $NEEDE
    ( export HIPAD_DAF_DETERMINISTIC=1; run_eval "$TESR" "$wd/iter_${IT3}_ema.pth" "$out" "${SELOPT[@]}" cudnn_benchmark=False ) || die "EP 평가 실패 s$s"
    $PY tools/eval_nusc_planning.py "$TESR" "$out/results.pkl" --out "$out/planning_nusc.json" || die "EP 계획 평가 실패 s$s"
    log "EP 시드 $s val 완료: $out"
done
log "=== EP 체인 완료 (M1 반사실은 별도) ==="
