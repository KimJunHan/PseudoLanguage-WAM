#!/bin/bash
# 새 파일(2026-11-18): reeval_det_sft_target_ablation_20261118.sh 의 13 개 평가가 끝나기를 기다렸다가
#   tools/nusc_planning_bootstrap_20261117.py(기존 도구, 수정 없음)로 표본별 지표 → 장면 단위 짝지은 부트스트랩(10,000 회)을 내고
#   Holm 보정(주 가족 = 상자·splat × GT·무작위 × L2·충돌 avg = 8 검정)을 붙인다. 출력은 새 폴더 results/nusc_bootstrap_detsft_20261118/ 만.
# 사용: setsid nohup bash scripts/nuscenes/boot_det_sft_target_ablation_20261118.sh > results/nusc_bootstrap_detsft_20261118/run.log 2>&1 < /dev/null &
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
source /home1/irteam/data-vol1/hipad_env.sh || { echo "hipad_env.sh 실패"; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../common.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=""
set -e
O=results/nusc_bootstrap_detsft_20261118
TEST=configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py
T=tools/nusc_planning_bootstrap_20261117.py
declare -A SRC
for s in 0 1 2; do
    SRC[gtsft_m${s}_box]=results/eval_hipad_nusc_laq_v2_teacher_stage3_sft_gt_s${s}_ema_detdaf_nb_box
    SRC[gtsft_m${s}_splat]=results/eval_hipad_nusc_laq_v2_teacher_stage3_sft_gt_s${s}_ema_detdaf_nb
    SRC[randc_m${s}_box]=results/eval_hipad_nusc_laq_v2_teacher_stage3_sft_randc_s${s}_ema_detdaf_nb_box
    SRC[randc_m${s}_splat]=results/eval_hipad_nusc_laq_v2_teacher_stage3_sft_randc_s${s}_ema_detdaf_nb
done
SRC[mcmc_m1_splat]=results/eval_hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_s1_ema_detdaf_nb
while : ; do
    miss=0
    for k in "${!SRC[@]}"; do [ -f "${SRC[$k]}/planning_nusc.json" ] || miss=$((miss + 1)); done
    [ $miss -eq 0 ] && break
    log "평가 대기: 남은 $miss 개 → 10분 뒤 다시 확인"; sleep 600
done
for k in "${!SRC[@]}"; do
    [ -f "$O/preds/$k.npz" ] || $PY $T extract "$k" "${SRC[$k]}/results.pkl" "$O"
done
$PY $T persample "$TEST" "$O"
$PY $T boot "$O" "$O/spec.json" | tee "$O/boot.log"
$PY - "$O" <<'PYEOF' | tee "$O/holm.txt"
import json, sys
O = sys.argv[1]
R = json.load(open(f"{O}/bootstrap_all.json"))
def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
fams = {"주 가족(8): 상자·splat(벌점 1.0 고정)": ["box_mcmc_vs_gtsft", "box_mcmc_vs_randc", "splat_mcmc_vs_gtsft", "splat_mcmc_vs_randc"],
        "상자만(4)": ["box_mcmc_vs_gtsft", "box_mcmc_vs_randc"],
        "splat 고정만(4)": ["splat_mcmc_vs_gtsft", "splat_mcmc_vs_randc"],
        "보조 splat 최종 표 그대로(4)": ["splatfinal_mcmc_vs_gtsft", "splatfinal_mcmc_vs_randc"]}
out = {}
for fam, ids in fams.items():
    tests = [(c, m) for c in ids for m in ("L2_m", "col_pct")]
    ps = [R[c][m]["avg"]["p_boot_two_sided"] for c, m in tests]
    adj = holm(ps)
    print(f"## {fam}")
    for (c, m), p, q in zip(tests, ps, adj):
        x = R[c][m]["avg"]
        print(f"  {c:28s} {m:8s} A {x['A']:.4f} B {x['B']:.4f} 차 {x['diff']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] p {p:.4f} Holm {q:.4f}")
        out.setdefault(fam, []).append(dict(comp=c, metric=m, p=p, p_holm=q, **x))
json.dump(out, open(f"{O}/holm.json", "w"), indent=1, ensure_ascii=False)
PYEOF
log "===== 부트스트랩 완료"
