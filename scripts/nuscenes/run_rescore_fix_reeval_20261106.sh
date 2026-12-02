#!/bin/bash
# 수정(2026-11-06): 사용자 승인 "rescore 버그 2건 수정 후 nuScenes 재평가" — docs/rescore_fix_20261106.md, 패치 docs/rescore_fix_20261106.diff.
#   ※ 패치는 독립 검토 2회 뒤 적용한다. 이 스크립트는 패치가 적용된 소스에서만 돈다(아래 검사). 만든 에이전트는 실행하지 않음.
#   대상(6): 2단계 EMA(results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim/iter_35160_ema.pth)
#            + 3단계 SFT EMA 5 군(gt_s0, gt_s1, mcmc_s0, mcmc_s1, randc_s0; iter_7032_ema.pth). config = run_mcmc_sft_20261105.sh 와 같은
#            configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py.
#   출력: evaluation/<기존 폴더>_rescorefix/ (새 폴더만 만든다. 이미 있으면 멈춘다 — 기존 evaluation/ 은 건드리지 않음).
#   방식(기본 MODE=plan): rescore 는 SparsePlanDecoder.decode(후처리)에서 계획 모드 점수만 바꾼다(검출·지도·운동 디코드와
#     순전파·시간 은행은 그 전에 끝남 → 지각 출력 불변). 그래서 tools/test.py 를 --out 만으로(지각 지표 계산 생략) 돌려
#     results.pkl 을 새로 만들고 tools/eval_nusc_planning.py 로 계획만 채점한다. 지각 지표는 기존 폴더 값을 그대로 쓴다 —
#     근거로 새/기존 results.pkl 의 비계획 키(boxes_3d·scores·trajs_3d·지도 등)와 plan_modes 차이를 compare_vs_orig.json 에 남긴다.
#     기존 results.pkl 에는 rescore 입력(검출 900 앵커·운동 전 모드)이 없어 GPU 추론 없이 다시 고를 수는 없다.
#     MODE=full 이면 run_eval(--eval bbox, 지각 지표 포함 전체)로 돈다.
#   GPU: GPU0 공용(CLAUDE.md 배정), HIPAD_ALLOW_GPU0=1, /tmp/claude-500/gpu0_timing.lock 을 잡고(다른 GPU0 시간 측정과 겹치지 않게) 실행.
#   실패하면 즉시 멈춘다(조용히 건너뛰지 않음). RESUME=1 일 때만 planning_nusc.json·compare_vs_orig.json 이 이미 있는 항목을
#     '완료'로 기록하고 다음으로 간다(그 외에는 출력 폴더가 있으면 멈춤).
#   사용(사용자가 직접):
#     source /home1/irteam/data-vol1/hipad_env.sh
#     setsid nohup bash scripts/nuscenes/run_rescore_fix_reeval_20261106.sh > results/cloud_gpu0_rescore_fix_reeval.log 2>&1 < /dev/null &
#     echo $! > results/.rescore_fix_reeval.pid      # 중지는 이 PID 로만: kill -- -$(cat results/.rescore_fix_reeval.pid) (setsid 프로세스 그룹)
#   수정(2026-11-06): DRY=1 = 사전 검사(패치·config·체크포인트·기존 평가·출력 폴더 없음)와 비교/요약 코드 자가 시험(합성 pkl·json, 스크래치 임시 폴더)만 하고
#     GPU 잠금·추론·출력 폴더 생성 없이 끝낸다. DRY_REAL=1 을 더하면 첫 항목 기존 results.pkl 을 자기 자신과 비교해 모드 매핑을 실데이터로 시험(CPU, 수 분).
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
set -e
set -o pipefail
export CUDA_VISIBLE_DEVICES=0
export HIPAD_ALLOW_GPU0=1
MODE=${MODE:-plan}
RESUME=${RESUME:-0}
DRY=${DRY:-0}  # 수정(2026-11-06): 사전 검사·자가 시험만(위 머리 주석)
DRY_REAL=${DRY_REAL:-0}  # 수정(2026-11-06): DRY 에서 실 results.pkl 자기 비교까지
CFG=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
SUMDIR=results/rescore_fix_20261106
GPU0_LOCK=/tmp/claude-500/gpu0_timing.lock
case "$MODE" in plan|full) ;; *) die "MODE=$MODE (plan|full 만)";; esac
[ "$DRY" = 1 ] || check_gpu 0  # 수정(2026-11-06): DRY 는 GPU 를 쓰지 않는다. #이전 check_gpu 0
[ -f "$CFG" ] || die "config 없음: $CFG"

# ---- 패치 적용 확인(미적용 소스로 돌면 기존 결과의 재현일 뿐이다)
grep -q 'ego_box\[:, X\] += offset \* torch.cos(ego_box\[:, YAW\])' models/head/motion_planning/plan_decoder.py \
    || die "plan_decoder.py 에 rescore 수정(열 색인 오프셋)이 없다 — docs/rescore_fix_20261106.diff 를 먼저 적용"
grep -q 'get_yaw(plan_reg_cat, self.ego_start_yaw)' models/head/motion_planning/plan_decoder.py \
    || die "plan_decoder.py 에 ego_start_yaw 수정이 없다"
$PY - "$CFG" <<'PYEOF' || die "config 의 plan_decoder 값이 nuScenes 기본(ego_start_yaw None→π/2, rescore_ego_offset 0.5)이 아니다"
import sys
from mmcv import Config
pd = Config.fromfile(sys.argv[1]).model.head.onedecoder_head.plan_decoder
ok = pd.get("with_rescore") is True and pd.get("ego_start_yaw", None) is None and pd.get("rescore_ego_offset", 0.5) == 0.5
print("plan_decoder:", {k: pd.get(k) for k in ("type", "ego_vehicle", "with_rescore", "ego_start_yaw", "rescore_ego_offset")})
sys.exit(0 if ok else 1)
PYEOF

# ---- 대상: 이름|체크포인트|기존 평가 폴더
ITEMS=(
  "stage2_e3_nuim_ema|results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim/iter_35160_ema.pth|evaluation/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_ema"
)
for a in gt_s0 gt_s1 mcmc_s0 mcmc_s1 randc_s0; do
  ITEMS+=("sft_${a}_ema|results/hipad_nusc_laq_v2_teacher_stage3_sft_${a}/iter_7032_ema.pth|evaluation/hipad_nusc_laq_v2_teacher_stage3_sft_${a}_ema")
done
# 시작 전 전부 검사(중간에 없는 파일로 멈추지 않게)
for it in "${ITEMS[@]}"; do
  IFS='|' read -r name ckpt old <<< "$it"
  [ -f "$ckpt" ] || die "체크포인트 없음: $ckpt"
  [ -f "$old/results.pkl" ] && [ -f "$old/planning_nusc.json" ] || die "기존 평가 없음: $old/{results.pkl,planning_nusc.json}"
  new="${old}_rescorefix"
  if [ -e "$new" ] && [ "$RESUME" != 1 ]; then die "출력 폴더가 이미 있다: $new (덮어쓰지 않음; 이어서 하려면 RESUME=1)"; fi
done
compare_pkl() {  # $1 기존 results.pkl, $2 새 results.pkl, $3 출력 json
  $PY - "$1" "$2" "$3" <<'PYEOF'
import sys, json, pickle, functools
import numpy as np, torch
_tl = torch.load
torch.load = functools.partial(_tl, map_location="cpu", weights_only=False)  # results.pkl 의 CUDA 텐서 → CPU
old = pickle.load(open(sys.argv[1], "rb")); new = pickle.load(open(sys.argv[2], "rb"))
torch.load = _tl
if len(old) != len(new):
    sys.exit(f"표본 수 다름: {len(old)} vs {len(new)}")
PLAN_SEL = {"plan_temp_2hz", "plan_mode_probs"}          # rescore 가 바꾸는 키
def arr(v):
    if hasattr(v, "tensor"): v = v.tensor
    if isinstance(v, torch.Tensor): return v.detach().float().numpy()
    if isinstance(v, np.ndarray) and v.dtype != object: return v.astype(np.float64)
    return None
def diff(a, b):
    if isinstance(a, (list, tuple)):
        if not isinstance(b, (list, tuple)) or len(a) != len(b): return float("inf")
        return max([diff(x, y) for x, y in zip(a, b)] + [0.0])
    if isinstance(a, dict):
        if not isinstance(b, dict) or set(a) != set(b): return float("inf")
        return max([diff(a[k], b[k]) for k in a] + [0.0])
    x, y = arr(a), arr(b)
    if x is None or y is None: return 0.0 if a == b else float("inf")
    if x.shape != y.shape: return float("inf")
    return float(np.abs(x - y).max()) if x.size else 0.0
# 수정(2026-11-06): 선택 변경 판정 = plan_temp_2hz 를 같은 표본 plan_modes(앞 차원 전부 펼친 (K,T,2), nuScenes (16,6,2)→16)의
#   가장 가까운 모드 색인으로 바꿔 기존↔새 색인이 다른 표본 수를 센다(DAF 등 GPU 비결정성의 미세 수치 차이를 '선택 변경'으로 세지 않음).
#   #이전 plan_temp_2hz L2 차이 > 1e-6 이면 변경(plan_sel_changed) — 이 값은 참고용 plan_sel_changed_raw_l2 로 남긴다.
def sel_idx(modes, sel):
    m = arr(modes); t = arr(sel)
    m = m.reshape(-1, *t.shape)                       # (K,T,2)
    d = np.abs(m - t[None]).reshape(m.shape[0], -1).max(-1)
    o = np.argsort(d)
    gap = float(d[o[1]] - d[o[0]]) if len(d) > 1 else float("inf")
    return int(o[0]), float(d[o[0]]), gap
st = {"n": len(old), "nonplan_max_absdiff": {}, "nonplan_samples_differ": {}, "plan_modes_max_absdiff": 0.0,
      "plan_modes_shape": None, "plan_sel_changed": 0, "plan_sel_changed_idx_raw": 0, "plan_sel_changed_raw_l2": 0, "plan_sel_max_l2_change_m": 0.0,
      "sel_nearest_max_dist_old": 0.0, "sel_nearest_max_dist_new": 0.0, "sel_ambiguous": 0, "probs_max_absdiff": 0.0,
      "sel_change_definition": "plan_temp_2hz -> nearest mode index in plan_modes (max-abs distance); count old/new index differ and the two old modes differ > 1 mm (idx_raw = any index differ)"}
for o, n in zip(old, new):
    o, n = o.get("img_bbox", o), n.get("img_bbox", n)
    if set(o) != set(n): sys.exit(f"키 다름: {sorted(set(o) ^ set(n))}")
    for k in o:
        if k in PLAN_SEL or k == "plan_modes": continue
        d = diff(o[k], n[k])
        st["nonplan_max_absdiff"][k] = max(st["nonplan_max_absdiff"].get(k, 0.0), d)
        st["nonplan_samples_differ"][k] = st["nonplan_samples_differ"].get(k, 0) + int(d > 0)
    st["plan_modes_max_absdiff"] = max(st["plan_modes_max_absdiff"], diff(o["plan_modes"], n["plan_modes"]))
    st["probs_max_absdiff"] = max(st["probs_max_absdiff"], diff(o["plan_mode_probs"], n["plan_mode_probs"]))
    if st["plan_modes_shape"] is None: st["plan_modes_shape"] = list(arr(o["plan_modes"]).shape)
    po, pn = arr(o["plan_temp_2hz"]), arr(n["plan_temp_2hz"])
    ch = float(np.linalg.norm(po - pn, axis=-1).max())
    st["plan_sel_changed_raw_l2"] += int(ch > 1e-6); st["plan_sel_max_l2_change_m"] = max(st["plan_sel_max_l2_change_m"], ch)
    io, do, go = sel_idx(o["plan_modes"], o["plan_temp_2hz"]); i_n, dn, gn = sel_idx(n["plan_modes"], n["plan_temp_2hz"])
    mo = arr(o["plan_modes"]).reshape(-1, *po.shape)
    distinct = float(np.abs(mo[io] - mo[i_n]).max()) > 1e-3   # 수정(2026-11-06): 1 mm 안의 중복·근접 모드 사이 색인 바뀜은 같은 궤적 → 변경 아님
    st["plan_sel_changed"] += int(io != i_n and distinct); st["plan_sel_changed_idx_raw"] += int(io != i_n)
    st["sel_nearest_max_dist_old"] = max(st["sel_nearest_max_dist_old"], do)
    st["sel_nearest_max_dist_new"] = max(st["sel_nearest_max_dist_new"], dn)
    st["sel_ambiguous"] += int(min(go, gn) < 1e-3)    # 가장 가까운 두 모드가 1 mm 안: 색인이 모호한 표본(참고)
st["perception_identical"] = all(v == 0.0 for v in st["nonplan_max_absdiff"].values()) and st["plan_modes_max_absdiff"] == 0.0
json.dump(st, open(sys.argv[3], "w"), indent=1, ensure_ascii=False)
print(json.dumps(st, ensure_ascii=False))
if not st["perception_identical"]:
    print("[주의] 지각/plan_modes 출력이 기존과 비트 동일하지 않다(GPU 비결정성 가능). 지각 지표 재사용이 엄밀하지 않으니 MODE=full 재평가를 검토.")
if max(st["sel_nearest_max_dist_old"], st["sel_nearest_max_dist_new"]) > 1e-3:
    print("[주의] plan_temp_2hz 가 plan_modes 의 어느 모드와도 1 mm 안에서 일치하지 않는 표본이 있다 — 모드 색인 매핑을 확인할 것.")
PYEOF
}

summarize() {  # 수정(2026-11-06): 요약을 함수로(DRY 자가 시험에서도 같은 코드). $1 출력 json, 나머지 ITEMS
  $PY - "$@" <<'PYEOF'
import sys, json
out = sys.argv[1]; rows = []
# 수정(2026-11-06): 충돌 지표 표기 — obj_box_col = 예측 궤적 충돌(GT 궤적도 충돌하는 시점 제외, 모델 비교용),
#   obj_col = GT 궤적 충돌률(모델과 무관한 상수, 참고). #이전 obj_col 만 보고(모델 간 상수라 비교 의미 없음)
print("pred_col = obj_box_col (예측 궤적 충돌, 비교 지표) | gt_col = obj_col (GT 궤적 충돌률, 모델 무관 상수)")
print(f"{'model':22s} {'L2avg old→new':>17s} {'pred_col3s old→new':>21s} {'pred_colavg old→new':>21s} "
      f"{'gt_colavg old→new':>19s} {'sel_chg(idx)':>12s} {'raw_l2_chg':>10s} {'percep_same':>11s}")
for it in sys.argv[2:]:
    name, ckpt, old = it.split("|"); new = old + "_rescorefix"
    a = json.load(open(f"{old}/planning_nusc.json")); b = json.load(open(f"{new}/planning_nusc.json"))
    c = json.load(open(f"{new}/compare_vs_orig.json"))
    rows.append(dict(name=name, ckpt=ckpt, old=old, new=new, old_plan=a, new_plan=b, compare=c,
                     metric_labels={"obj_box_col": "predicted-trajectory collision (excl. GT-colliding steps)",
                                    "obj_col": "GT-trajectory collision rate (model-independent)"}))
    print(f"{name:22s} {a['L2']['avg']:.4f}→{b['L2']['avg']:.4f}  {a['obj_box_col']['3s']:.5f}→{b['obj_box_col']['3s']:.5f}  "
          f"{a['obj_box_col']['avg']:.5f}→{b['obj_box_col']['avg']:.5f}  {a['obj_col']['avg']:.5f}→{b['obj_col']['avg']:.5f}  "
          f"{c['plan_sel_changed']:>12d} {c['plan_sel_changed_raw_l2']:>10d} {str(c['perception_identical']):>11s}")
json.dump(rows, open(out, "w"), indent=1, ensure_ascii=False)
print("요약:", out)
PYEOF
}

if [ "$DRY" = 1 ]; then  # 수정(2026-11-06): 자가 시험 — 합성 결과로 compare_pkl·summarize 를 돌린다(저장소·evaluation 에 쓰지 않음)
  T=$(mktemp -d "${TMPDIR:-/tmp}/rescore_dry.XXXXXX")
  log "DRY: 사전 검사 통과(항목 ${#ITEMS[@]}). 자가 시험 폴더 $T"
  $PY - "$T" <<'PYEOF' || die "DRY 합성 결과 생성 실패"
import sys, pickle, json, numpy as np, torch
T = sys.argv[1]; g = np.random.default_rng(0)
def rec(modes, sel, probs):
    return {"img_bbox": {"boxes_3d": torch.zeros(3, 9), "scores_3d": torch.ones(3), "plan_modes": torch.tensor(modes),
                         "plan_temp_2hz": torch.tensor(sel), "plan_mode_probs": torch.tensor(probs)}}
old, new = [], []
for i in range(5):
    m = g.normal(size=(16, 6, 2)).astype(np.float32); p = g.random(16).astype(np.float32)
    j = i % 16; k = j if i < 3 else (j + 1) % 16                     # 표본 3·4 만 선택 변경
    noise = np.float32(1e-5) if i == 1 else np.float32(0)            # 표본 1: DAF 수준 잡음(색인 동일)
    old.append(rec(m, m[j], p)); new.append(rec(m + noise, m[k] + noise, p))
pickle.dump(old, open(f"{T}/old.pkl", "wb")); pickle.dump(new, open(f"{T}/new.pkl", "wb"))
pj = {"L2": {"avg": 0.5}, "obj_col": {"3s": 0.006, "avg": 0.0067}, "obj_box_col": {"3s": 0.001, "avg": 0.0004}}
import os; os.makedirs(f"{T}/m", exist_ok=True); os.makedirs(f"{T}/m_rescorefix", exist_ok=True)
json.dump(pj, open(f"{T}/m/planning_nusc.json", "w")); json.dump(pj, open(f"{T}/m_rescorefix/planning_nusc.json", "w"))
PYEOF
  compare_pkl "$T/old.pkl" "$T/new.pkl" "$T/m_rescorefix/compare_vs_orig.json" || die "DRY compare_pkl 실패"
  $PY - "$T/m_rescorefix/compare_vs_orig.json" <<'PYEOF' || die "DRY compare_pkl 기대값 불일치"
import sys, json
c = json.load(open(sys.argv[1]))
exp = dict(plan_sel_changed=2, plan_sel_changed_raw_l2=3, perception_identical=False, plan_modes_shape=[16, 6, 2])
bad = {k: (c[k], v) for k, v in exp.items() if c[k] != v}
print("DRY compare 기대값:", "OK" if not bad else bad); sys.exit(1 if bad else 0)
PYEOF
  summarize "$T/summary.json" "dry|none|$T/m" || die "DRY 요약 실패"
  if [ "$DRY_REAL" = 1 ]; then
    IFS='|' read -r name ckpt old <<< "${ITEMS[0]}"
    log "DRY_REAL: $old/results.pkl 자기 비교"
    compare_pkl "$old/results.pkl" "$old/results.pkl" "$T/real_self.json" || die "DRY_REAL 실패"
  fi
  for it in "${ITEMS[@]}"; do IFS='|' read -r name ckpt old <<< "$it"; log "DRY 계획: $name: $PY tools/test.py $CFG $ckpt --out ${old}_rescorefix/results.pkl → eval_nusc_planning → compare"; done
  log "DRY 완료(GPU 잠금·추론·출력 폴더 없음). 자가 시험 폴더 $T"; exit 0
fi

mkdir -p "$SUMDIR"
exec 8>"$GPU0_LOCK"
log "GPU0 잠금 대기: $GPU0_LOCK"
flock 8 || die "GPU0 잠금 실패"
log "GPU0 잠금 획득 (MODE=$MODE)"

for it in "${ITEMS[@]}"; do
  IFS='|' read -r name ckpt old <<< "$it"
  new="${old}_rescorefix"
  if [ "$RESUME" = 1 ] && [ -f "$new/planning_nusc.json" ] && [ -f "$new/compare_vs_orig.json" ]; then
    log "=== $name: $new 이미 완료(RESUME=1) — 다시 돌리지 않음"; continue
  fi
  log "=== $name: $ckpt → $new (MODE=$MODE)"
  mkdir -p "$new"
  if [ "$MODE" = full ]; then
    run_eval "$CFG" "$ckpt" "$new" || die "전체 평가 실패: $name"
  else
    exec 9>"$new/.eval.lock"
    flock -n 9 || die "$new 에 대한 평가가 이미 실행 중"
    $PY tools/test.py "$CFG" "$ckpt" --out "$new/results.pkl" 2>&1 | tee "$new/infer_$(date +%m%d_%H%M).log" \
        || die "추론 실패: $name"
    exec 9>&-
  fi
  [ -f "$new/results.pkl" ] || die "results.pkl 없음: $new"
  $PY tools/eval_nusc_planning.py "$CFG" "$new/results.pkl" --out "$new/planning_nusc.json" || die "계획 평가 실패: $name"
  compare_pkl "$old/results.pkl" "$new/results.pkl" "$new/compare_vs_orig.json" || die "기존 결과 비교 실패: $name"
done

# ---- 요약: 기존 vs 수정
summarize "$SUMDIR/summary.json" "${ITEMS[@]}" || die "요약 실패"
log "=== 완료 ==="
