#!/bin/bash
# b2d_eval.sh 결과 집계 — Bench2Drive 공식 도구로 DS/SR, Efficiency/Comfortness, Multi-Ability 를 계산한다.
#   bash eval/b2d_summary.sh [eval_out/hipad_b2d_stage2]
# Multi-Ability 계산(ability_benchmark.py)은 CARLA 맵 정보를 쓰므로 CARLA 서버가 필요하다 (CARLA_HOST:CARLA_PORT).
set -e
OUT=$(realpath ${1:-/workspace/sv/eval_out/hipad_b2d_stage2})
B2D=${HIPAD_ROOT:-/opt/HiP-AD}/bench2drive
mkdir -p "$OUT/merged"
cp "$OUT"/result_*.json "$OUT/merged/"
cd $B2D
echo "== Driving Score / Success Rate"
python tools/merge_route_json.py -f "$OUT/merged" > /dev/null    # 공식 집계 (항상 /220 로 나눔)
M=$OUT/merged/merged.json
python - "$M" <<'PY' | tee "$OUT/summary_ds_sr.txt"
import json, sys
d = json.load(open(sys.argv[1])); n = d["eval num"]
rs = d["_checkpoint"]["records"]
print(f"routes evaluated: {n}/220")
print(f"Driving Score (official, /220): {d['driving score']:.2f}   Success Rate: {100 * d['success rate']:.2f}%")
if n and n != 220:
    print(f"  (평가된 {n}개 기준 DS {sum(r['scores']['score_composed'] for r in rs) / n:.2f})")
PY
echo "== Efficiency / Comfortness (Smoothness)"
# vis 폴더는 worker 별 "split_i_" 접두사가 붙어 있으므로 record.save_name 으로 찾을 수 있게 symlink 디렉터리를 만든다
rm -rf "$OUT/merged/vis"; mkdir -p "$OUT/merged/vis"
for d in "$OUT"/vis/*/; do b=$(basename "$d"); ln -s "$d" "$OUT/merged/vis/${b#split_*_}"; done
# metric_info.json 이 없는 route(크래시 등)는 제외한 사본으로 계산
python - "$M" "$OUT/merged/vis" <<'PY'
import json, os, sys
d = json.load(open(sys.argv[1])); rs = d["_checkpoint"]["records"]
keep = [r for r in rs if os.path.exists(os.path.join(sys.argv[2], r["save_name"], "metric_info.json"))]
print(f"metric_info 있는 route {len(keep)}/{len(rs)}")
d["_checkpoint"]["records"] = keep; json.dump(d, open(sys.argv[1].replace("merged.json", "merged_eff.json"), "w"))
PY
python tools/efficiency_smoothness_benchmark.py -f "${M%merged.json}merged_eff.json" -m "$OUT/merged/vis" 2>&1 | tee "$OUT/summary_eff_comf.txt" || true
echo "== Multi-Ability"
# ability_benchmark 는 PythonAPI 의 agents 모듈과 CARLA 서버(없으면 CARLA_ROOT 로 직접 띄움)가 필요
if [ -z "$SKIP_ABILITY" ]; then
  PYTHONPATH=/opt/carla/PythonAPI/carla:$PYTHONPATH CARLA_ROOT=${CARLA_ROOT:-/workspace/sv/eval/carla_shim} \
  python tools/ability_benchmark.py -r "$M" -t ${CARLA_HOST:-localhost} -p ${CARLA_PORT:-2000} 2>&1 | tee "$OUT/summary_ability.txt" || true
else echo "(SKIP_ABILITY 설정으로 생략)"; fi
