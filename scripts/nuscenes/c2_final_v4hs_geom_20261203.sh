#!/bin/bash
# 수정(2026-12-04): 추가 등록 C(교사 교체 v4H → v4HS) — c2_final_v4h_geom_20261203.sh(해시 고정) 사본. 실제 모드 입력·출력만 바꿈:
#   캐시 data/nuscenes/laq_cache_v4hs(reghead decoded), τ = results/teacher_v4hs_20261203/tau_v4HS_{A,B}.json, 출력 results/c2_final_v4hs_20261203/geom. 방법·도구는 그대로.
# 신규(2026-12-03 22시대): v4H reghead 교사 기하 사전 재구성(CPU) — 사전 등록 docs/c2_final_v4h_prereg_20261203.md 추가 등록 A1.
#   1) build_geom_reghead.py(점수 ≥ τ_T 상위 8, 등속 변위, 지도 = v4H 텍스트) → 2) 보정 칸 표(build_slots 사본) → 3) train 2 겹 장면 교차 선택(crossval 사본, 12-01 과 같은 방법)
#   → 4) train 전체 적합 + 보정 npz(final 사본; val 측정은 보고 전용, 어떤 선택에도 쓰지 않음) → 5) GGS 보정 json(calib_teacher_geom_nusc.py 무수정, train 겹 A 만).
#   지도 사전 없음(추론 경량화 A, 추가 등록 A2). MODE=dry: reghead 대신 GT+잡음 가짜 decoded·기존 v2 색인 텍스트·final TGC_DRY=1(val 안 읽음) — 결과 아님, 파이프라인 검사 전용. 출력 results/c2_final_v4h_20261203/geom_dry.
#   실패는 멈춤(건너뛰기 없음). GPU 를 쓰지 않는다.
source /home1/irteam/data-vol1/hipad_env.sh >/dev/null 2>&1 || exit 1
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
export PYTHONPATH=. CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
PY=/home1/irteam/data-vol1/anaconda3/envs/hipad_bw/bin/python
MODE=${MODE:-real}; R=results/c2_final_v4h_20261203; GC=tools/c2_final_v4h/geom
if [ $MODE = dry ]; then
    O=${DRY_OUT:-$R/geom_dry}; export V4H_TGC_OUT=$O/geom_calib V4H_GEOM_IN=$O/teacher_geom_reghead.npz V4H_GEOM_OUT=$O/teacher_geom_calib_v4h.npz V4H_INDEX=data/nuscenes/laq_cache/_index TGC_DRY=1
    B=(--cache_root data/nuscenes/laq_cache --tau_const 0.2 --dry_gt)
else
    O=results/c2_final_v4hs_20261203/geom; export V4H_TGC_OUT=$O/geom_calib V4H_GEOM_IN=$O/teacher_geom_reghead.npz V4H_GEOM_OUT=$O/teacher_geom_calib_v4hs.npz V4H_INDEX=data/nuscenes/laq_cache_v4hs/_index
    B=(--cache_root data/nuscenes/laq_cache_v4hs --tau_A results/teacher_v4hs_20261203/tau_v4HS_A.json --tau_B results/teacher_v4hs_20261203/tau_v4HS_B.json)
fi
mkdir -p $O/geom_calib; LOG=$O/run.log
L() { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
die() { L "[중단] $*"; exit 1; }
[ -f $O/DONE ] && { L "이미 끝남"; exit 0; }
L "시작 MODE=$MODE pid $$"
[ -f $O/teacher_geom_nusc_ggs.npz ] || $PY $GC/build_geom_reghead.py "${B[@]}" --out $O >> $LOG 2>&1 || die "build_geom_reghead"
L "1) 기하 npz 끝 $(cat $O/build_stats.json | tr -d '\n' | cut -c1-200)"
[ -f $O/geom_calib/slots.pkl ] || $PY $GC/geom_calib/build_slots.py >> $LOG 2>&1 || die "build_slots"
L "2) 칸 표 끝"
[ -f $O/geom_calib/selection.json ] || $PY $GC/geom_calib/crossval.py >> $LOG 2>&1 || die "crossval"
L "3) train 교차 선택 끝 $(tr -d '\n ' < $O/geom_calib/selection.json | cut -c1-200)"
[ -f $V4H_GEOM_OUT ] || $PY $GC/geom_calib/final.py >> $LOG 2>&1 || die "final"
[ $MODE = dry ] && GO=$O/geom_calib/dry_teacher_geom_calib.npz || GO=$V4H_GEOM_OUT
[ -f $GO ] || die "보정 npz 없음 $GO"
L "4) 보정 npz 끝 $GO"
[ -f $O/calib_teacher_geom_nusc.json ] || $PY tools/nuscenes/ggs/calib_teacher_geom_nusc.py --geom $O/teacher_geom_nusc_ggs.npz \
    --pkl results/ggs_nusc_20261201/infos/nuscenes_infos_ggsA_train.pkl --out $O/calib_teacher_geom_nusc.json >> $LOG 2>&1 || die "GGS 보정"
L "5) GGS 보정 json 끝"
# 6) 디코더 소비 검사: ggs_field.teacher_field 가 새 npz·json 을 읽고 유한한 장을 내는지(표본 64 개)
$PY - "$GO" "$O/calib_teacher_geom_nusc.json" >> $LOG 2>&1 <<'PYEOF' || die "teacher_field 검사"
import sys, numpy as np
sys.path.insert(0, "tools/nusc_ggs_rerank")
import ggs_field as GF
g = np.load(sys.argv[1]); toks = [str(t) for t in g["tokens"][:64]]
f = GF.teacher_field(toks, sys.argv[1], sys.argv[2])
for k in ("mean0", "cov0"):
    assert np.isfinite(f[k]).all(), k
print("teacher_field OK", {k: getattr(v, "shape", None) for k, v in f.items() if hasattr(v, "shape")})
PYEOF
L "6) teacher_field 검사 통과"
sha256sum $GO $O/calib_teacher_geom_nusc.json $O/teacher_geom_reghead.npz > $O/outputs.sha256
touch $O/DONE; L "끝"
