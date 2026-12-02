#!/bin/bash
# 수정(2026-11-24): 사용자 지시 "2단계 인지 손실 대책 — 같은 시작점에서 6,000 iter 짧은 2단계 4 갈래 시험, train 부분집합에서 판정" — 새 스크립트.
#   기동은 독립 검토 2회 + 사용자 승인 뒤. 설계 docs/nusc_perception_pilots_20261124.md.
#   갈래(시작점 모두 언어 1단계 EMA results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth, 레시피·배치 8×6 = 본 2단계와 같음,
#   길이만 6,000 iter, lr 은 본 학습 35,160 iter 일정의 처음 6,000 iter 와 비트 단위로 같음):
#     0 증류 없음                       configs/nuscenes/v2_teacher/stage2/pilot_6k/arm0_base.py
#     1 레이더 교사 예측 증류 그대로     .../pilot_6k/arm1_rdistill.py
#     2 레이더 증류 + w_map_cls 0.33     .../pilot_6k/arm2_rdistill_mapcls033.py
#     3 언어 1단계 EMA 교사 자기 증류    .../pilot_6k/arm3_selfdistill.py
#   갈래마다: 학습 → EMA 변환(iter 6000) → train 부분집합(장면 4 번째마다, 7,034 표본) 결정적 추론(tools/nusc_trainsub_eval.py infer)
#             → CPU 평가(검출 mAP·NDS, 지도 클래스별 AP·mAP, AMOTA, 추적 점수 중앙값, 계획 L2·충돌; ... eval).
#   네 갈래가 끝나면 tools/nusc_pilot_decide.py 가 갈래 0 대비 미리 정한 규칙으로 통과 갈래를 출력한다(→ results/pilot6k_nusc_s2_decision.{json,txt}).
#   통과 갈래의 본 체인은 scripts/nuscenes/chain_percep_arm_20261124.sh(ARM=<번호>) — 이 스크립트는 띄우지 않는다.
#   GPU: 기본 GPU0(HIPAD_ALLOW_GPU0=1 필수). 갈래 0·1 을 바로 띄우고, 갈래 2·3 은 그 GPU 여유 VRAM ≥ NEED_GB(기본 25 GiB)일 때 같은 GPU 에
#        띄운다(아니면 10 분마다 다시 확인하며 대기). GPU2(CARLA)·GPU3(NAVSIM) 은 쓰지 않는다(스크립트가 막음).
#   사용(실행 중 편집 금지 → 실행마다 사본):
#     cp scripts/nuscenes/pilot_percep_6k_20261124.sh results/pilot_percep_6k.run_$(date +%m%d_%H%M).sh
#     HIPAD_ALLOW_GPU0=1 setsid nohup bash results/pilot_percep_6k.run_<시각>.sh >> results/cloud_gpu0_pilot_percep_6k.log 2>&1 < /dev/null &
#   CHAIN_DRYRUN=1: CPU 사전 검사만(config 빌드·상속 차이·lr 동일성·교사 적재·학생 키 = 평가 모델 키·부분집합 pkl) 하고 끝낸다.
#   CHAIN_DRYRUN=2: 위 검사 + 갈래 1·2·3 GPU 2 iter 스모크(results/pilot6k_smoke/, 갈래당 ≈ 20 GiB 몇 분; 결과 폐기용 폴더).
#   ARMS="0 1 2 3"(기본)로 일부 갈래만. 끝난 단계는 건너뛰고(재개), 실패하면 그 갈래를 멈춘다(건너뛰기·무시 없음).
G=${GPU:-0}
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G
cd /home1/irteam/data-vol1/src/HiP-AD_refactor || exit 1
source scripts/common.sh
set -o pipefail

case "$G" in 1) ;; 0) [ "${HIPAD_ALLOW_GPU0:-0}" = 1 ] || die "GPU0 은 HIPAD_ALLOW_GPU0=1 필요" ;; *) die "GPU$G 는 지원 안 함(0 또는 1; GPU2 = CARLA, GPU3 = NAVSIM)" ;; esac
check_gpu 0

P=configs/nuscenes/v2_teacher/stage2/pilot_6k
TE=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
S1CK=results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth
TCK=results/hipad_nusc_token_radar_e3_nuim_stage1/iter_175600_ema.pth
IT=6000
NEED_GB=${NEED_GB:-25}
ARMS=${ARMS:-"0 1 2 3"}
declare -A CFG=([0]=$P/arm0_base.py [1]=$P/arm1_rdistill.py [2]=$P/arm2_rdistill_mapcls033.py [3]=$P/arm3_selfdistill.py)
declare -A RUN=([0]=pilot6k_nusc_s2_arm0_base [1]=pilot6k_nusc_s2_arm1_rdistill [2]=pilot6k_nusc_s2_arm2_rdistill_mapcls033 [3]=pilot6k_nusc_s2_arm3_selfdistill)
DEC=results/pilot6k_nusc_s2_decision

exec 7>"results/.pilot_percep_6k.lock"; flock -n 7 || die "짧은 2단계 시험 스크립트가 이미 실행 중"
log "=== 인지 짧은 2단계 시험 시작: GPU$G, 갈래 [$ARMS], CHAIN_DRYRUN=${CHAIN_DRYRUN:-0} ==="

# ---- 사전 검사(CPU) ----
for f in ${CFG[0]} ${CFG[1]} ${CFG[2]} ${CFG[3]} $TE $S1CK $TCK configs/nuscenes/v2_teacher/stage1/train_e3_nuim_ddp4.py \
         configs/nuscenes/token_radar/e3_nuim/stage1/train.py models/distill/perception_distill.py models/distill/self_distill.py \
         mmdet3d_plugin/apis/fixed_horizon_lr_hook.py tools/nusc_pilot_register.py tools/self_distill_register.py \
         tools/nusc_trainsub_eval.py tools/select_track_postproc.py tools/nusc_pilot_decide.py tools/ema_to_ckpt.py tools/eval_nusc_planning.py \
         data/infos/nuscenes_infos_train.pkl data/infos/nuscenes_fusion_infos_train.pkl \
         mmdet3d_plugin/ops/daf_det/deformable_aggregation_det_ext.cpython-310-x86_64-linux-gnu.so; do
    [ -f "$f" ] || die "없음: $f"
done
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 $PY - "$P" "$S1CK" "$TCK" "$TE" "$IT" <<'PYEOF' || die "사전 검사 실패"
import importlib, json, sys
sys.path.insert(0, ".")
import torch
from mmcv import Config, build_from_cfg
from mmcv.utils import import_modules_from_strings
P, S1CK, TCK, TE, IT = sys.argv[1:]; IT = int(IT)
D = "configs/nuscenes/v2_teacher/stage2/"
arm = {k: Config.fromfile(f"{P}/{f}") for k, f in
       {0: "arm0_base.py", 1: "arm1_rdistill.py", 2: "arm2_rdistill_mapcls033.py", 3: "arm3_selfdistill.py"}.items()}
ref = {0: Config.fromfile(D + "train_e3_nuim.py"), 1: Config.fromfile(D + "radar_distill/train_e3_nuim_rdistill.py"),
       3: Config.fromfile(D + "self_distill/train_e3_nuim_selfdistill.py")}
def flat(c):
    d = json.loads(json.dumps(c._cfg_dict.to_dict(), default=str))
    for k in ("lr_config", "runner", "run_name", "custom_imports"):
        d.pop(k)
    return d
# (a) 길이·lr 일정만 다르다: 갈래 0·1·3 = 각 본 config 와 그 밖 모든 키 같음, 갈래 2 = 갈래 1 과 w_map_cls 만 다름
for k in (0, 1, 3):
    a, b = flat(arm[k]), flat(ref[k])
    diff = [x for x in set(a) | set(b) if a.get(x) != b.get(x)]
    assert not diff, (k, diff)
a2, a1 = flat(arm[2]), flat(arm[1])
assert a2["model"]["distill_loss"] == dict(a1["model"]["distill_loss"], w_map_cls=0.33), a2["model"]["distill_loss"]
a2["model"]["distill_loss"]["w_map_cls"] = a1["model"]["distill_loss"]["w_map_cls"]
assert a2 == a1
for k, c in arm.items():
    assert c.runner.max_iters == IT and c.lr_config.policy == "FixedHorizonCosineAnnealing" and c.lr_config.horizon_iters == 35160
    assert c.load_from.lstrip("./") == S1CK and c.data.samples_per_gpu == 8 and c.optimizer_config.cumulative_iters == 6
    assert c.get("fp16") == ref[0].get("fp16") and c.custom_hooks == ref[0].custom_hooks
    assert "tools.nusc_pilot_register" in c.custom_imports.imports
assert arm[1].model.distill_teacher.checkpoint == TCK and arm[3].model.distill_teacher.checkpoint == S1CK
# (b) lr: 매 iter 본 학습 처음 6,000 iter 와 같음(mmcv 훅을 그대로 만들어 계산)
import_modules_from_strings(**arm[3].custom_imports)
importlib.import_module("projects.mmdet3d_plugin")
from mmcv.runner import HOOKS
class R: pass
def lrs(lc, max_iters):
    lc = dict(lc); lc["type"] = lc.pop("policy") + "LrUpdaterHook"; lc["by_epoch"] = False
    h = build_from_cfg(lc, HOOKS); r = R(); r.max_iters = max_iters; out = []
    for i in range(IT):
        r.iter = i; h.regular_lr = [h.get_lr(r, 2e-5)]
        out.append(h.get_warmup_lr(i)[0] if i < h.warmup_iters else h.regular_lr[0])
    return out
assert lrs(arm[0].lr_config, IT) == lrs(ref[0].lr_config, ref[0].runner.max_iters), "lr 일정 불일치"
print(f"[OK] lr 일정: 0..{IT - 1} iter 모두 본 학습(35,160)과 같음")
# (c) 교사 적재(CPU)·교사가 state_dict 밖·학생 키 = 평가 모델 키
from mmdet.models import build_detector
te = Config.fromfile(TE); import_modules_from_strings(**te.custom_imports)
keys_te = list(build_detector(te.model, test_cfg=te.get("test_cfg")).state_dict().keys())
for k in (1, 3):   # 갈래 2 의 모델 = 갈래 1 (가중치 값만 다름, 위 (a))
    import_modules_from_strings(**arm[k].custom_imports)
    m = build_detector(arm[k].model, train_cfg=arm[k].get("train_cfg"), test_cfg=arm[k].get("test_cfg"))
    T = m._teacher[0]
    sk = list(m.state_dict().keys())
    assert sk == keys_te, f"갈래 {k}: 학생 state_dict 키가 평가 모델과 다르다"
    assert not any(p.requires_grad for p in T.parameters()) and not T.training
    assert all(id(p) not in {id(q) for q in m.parameters()} for p in T.parameters())
    if k == 3:
        sd = torch.load(S1CK, map_location="cpu", weights_only=False)["state_dict"]
        tsd = T.state_dict()
        assert all(torch.equal(tsd[x], sd[x]) for x in tsd), "자기 증류 교사 가중치 != 1단계 EMA"
        assert not hasattr(T, "sensor_token_encoder") and type(T).__name__ == "SparseDetector"
    print(f"[OK] 갈래 {k}: {type(m).__name__}, 교사 {type(T).__name__} 동결·state_dict 밖, 학생 키 {len(sk)} = 평가 모델")
PYEOF
CUDA_VISIBLE_DEVICES="" $PY -c "import sys; sys.path.insert(0,'.'); from tools.nusc_trainsub_eval import ensure_subset; p,n=ensure_subset(4); print('[OK] train 부분집합', p, '장면', len(n))" \
    || die "train 부분집합 준비 실패"
[ "${CHAIN_DRYRUN:-0}" = 1 ] && { log "CHAIN_DRYRUN=1 — CPU 사전 검사 통과, 종료"; exit 0; }
if [ "${CHAIN_DRYRUN:-0}" = 2 ]; then
    for k in 1 2 3; do
        wait_gpu "$NEED_GB" "스모크 갈래 $k"
        sw=results/pilot6k_smoke/arm$k; mkdir -p "$sw"
        $PY tools/train.py "${CFG[$k]}" --no-validate --work-dir "$sw" --seed 0 \
            --cfg-options runner.max_iters=2 checkpoint_config.interval=1000000 2>&1 | tee -a "$sw/smoke.log" | grep -E "Iter \[|loss|Error|error" | tail -5
        [ "${PIPESTATUS[0]}" = 0 ] || die "갈래 $k 2 iter 스모크 실패(로그 $sw/smoke.log)"
        grep -q "distill_loss_det_cls" "$sw/smoke.log" || log "주의: 갈래 $k 스모크 로그에 증류 손실이 찍히지 않았다(로그 간격 50 — 2 iter 에선 정상)"
    done
    log "CHAIN_DRYRUN=2 — 스모크 통과, 종료"; exit 0
fi

run_arm() {   # run_arm <번호> — 학습 → EMA → train 부분집합 추론 → CPU 평가
    local k=$1 cfg=${CFG[$1]} wd=results/${RUN[$1]}
    local ev=$wd/eval_trainsub_ema$IT
    exec 8>"results/.pilot6k_wd_${RUN[$k]}.lock"; flock -n 8 || { log "갈래 $k: 작업 폴더를 다른 실행이 쓰는 중"; return 1; }
    if [ -f "$wd/iter_$IT.pth" ] && [ -f "$wd/ema_iter_$IT.pth" ]; then log "갈래 $k 학습 이미 완료 — 건너뜀"; else
        run_train "$cfg" "$wd" || { log "갈래 $k 학습 실패"; return 1; }
        [ -f "$wd/iter_$IT.pth" ] && [ -f "$wd/ema_iter_$IT.pth" ] || { log "갈래 $k: iter_$IT.pth / ema_iter_$IT.pth 없음"; return 1; }
    fi
    [ -f "$wd/iter_${IT}_ema.pth" ] || CUDA_VISIBLE_DEVICES="" $PY tools/ema_to_ckpt.py "$wd" $IT --config "$TE" || { log "갈래 $k EMA 변환 실패"; return 1; }
    if [ ! -f "$ev/summary.json" ]; then
        ( export HIPAD_DAF_DETERMINISTIC=1
          $PY tools/nusc_trainsub_eval.py infer "$TE" "$wd/iter_${IT}_ema.pth" --out "$ev" --scene_stride 4 ) || { log "갈래 $k train 부분집합 추론 실패"; return 1; }
        CUDA_VISIBLE_DEVICES="" $PY tools/nusc_trainsub_eval.py eval --out "$ev" || { log "갈래 $k train 부분집합 평가 실패"; return 1; }
    fi
    log "갈래 $k 완료: $ev/summary.json"
}

for k in $ARMS; do
    [ -n "${CFG[$k]:-}" ] || die "알 수 없는 갈래 $k"
    if [ "$k" = 2 ] || [ "$k" = 3 ]; then
        # 갈래 0·1 이 메모리를 잡은 뒤에 여유를 본다(학습 시작 후 첫 iter 까지 ≈ 3~5 분)
        sleep "${ARM_START_GAP:-600}"
        wait_gpu "$NEED_GB" "갈래 $k 학습"
    else
        [ "$k" = 1 ] && sleep 120
        wait_gpu "$NEED_GB" "갈래 $k 학습"
    fi
    ( run_arm "$k" ) >> "results/${RUN[$k]}.chain.log" 2>&1 &
    log "갈래 $k 시작(PID $!, 로그 results/${RUN[$k]}.chain.log)"
done
wait
for k in 0 1 2 3; do
    [ -f "results/${RUN[$k]}/eval_trainsub_ema$IT/summary.json" ] || { log "갈래 $k 평가 결과가 없다 — 판정 보류(그 갈래 로그 확인)"; exit 1; }
done
CUDA_VISIBLE_DEVICES="" $PY tools/nusc_pilot_decide.py --base "results/${RUN[0]}/eval_trainsub_ema$IT" \
    --arm 1="results/${RUN[1]}/eval_trainsub_ema$IT" --arm 2="results/${RUN[2]}/eval_trainsub_ema$IT" \
    --arm 3="results/${RUN[3]}/eval_trainsub_ema$IT" --out "$DEC.json" | tee "$DEC.txt" || die "판정 실패"
log "=== 완료: 판정 $DEC.txt — 통과 갈래의 본 체인은 scripts/nuscenes/chain_percep_arm_20261124.sh ARM=<번호> (사용자 승인 뒤) ==="
