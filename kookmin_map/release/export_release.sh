#!/usr/bin/env bash
# 공개용 묶음 만들기 (작업 폴더는 건드리지 않고 복사만 함).
#   bash release/export_release.sh [OUT=~/sv_release] [--with-pcd]
# 결과:
#   $OUT/github/      소스·환경 설정 (화이트리스트 복사 + VWorld 키 제거) → git init 후 GitHub push
#   $OUT/hf_model/    강화학습 체크포인트·평가 결과            → huggingface model repo
#   $OUT/hf_dataset/  HD 지도·CARLA 월드·실험 로그·논문 자료   → huggingface dataset repo
# 마지막에 세 폴더 전체에서 VWorld 키·토큰 패턴을 검사하고, 발견되면 실패(exit 1)한다.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$HOME/sv_release}"; WITH_PCD=0; [[ "${2:-}" == "--with-pcd" ]] && WITH_PCD=1
MAPS="${AW_MAPS:-$HOME/autoware_data/maps}"
rm -rf "$OUT"; mkdir -p "$OUT"/{github,hf_model,hf_dataset}
KEYFILE="$SRC/sonata/map/vworld_key.txt"; KEY=""; [[ -f "$KEYFILE" ]] && KEY="$(tr -d ' \r\n' < "$KEYFILE")"

# ---------------- 1. GitHub: 소스 화이트리스트
cd "$SRC"
find . \( -path ./sonata/slam/.venv -o -name __pycache__ -o -path ./build -o -path ./install -o -path ./log -o -path ./logs \
          -o -path ./eval_out -o -path ./sonata/slam/data -o -path ./sonata/slam/out -o -path ./sonata/map/kookmin \
          -o -path "./sonata/졸업논문 발표자료" -o -name "dump*" -o -name glim_rt -o -path ./sonata/map/in_door_kookmin_sonata_bag -o -path ./rl/runs -o -path "./rl/runs_v*" -o -path ./.claude -o -path ./report/ppt_build -o -name .git \
          -o -path ./third_party -o -path ./laq_ckpts -o -path ./.venvs -o -path "./rl/pid_track/runs" -o -path "./rl/wam_cl/runs" -o -path ./rl/teacher_lite/frames \) -prune -o \
     -type f -size -5M \( -name "*.py" -o -name "*.sh" -o -name "*.md" -o -name "*.yaml" -o -name "*.yml" -o -name "*.xml" -o -name "*.toml" \
          -o -name "*.cfg" -o -name "*.rviz" -o -name "Dockerfile" -o -name "*.Dockerfile" -o -name "*.qgs" -o -name ".env.example" \
          -o -name "*.lock.txt" -o \( -name "*.json" -size -200k \) \) -print \
  | grep -vE '_pre_|_v20261120|_INVALID|/scenario_env_v[0-9]+\.py$|/problem2_probe_pre|vworld_key|/test_map_infos|\.gpkg' \
  | sed 's|^\./||' > "$OUT/github_files.txt"
# 그림·논문 자료(작은 것)
find sonata/hdmap/paper -maxdepth 2 -type f \( -name "*.png" -o -name "*.pdf" -o -name "*.ttf" \) -size -8M | grep -v "_v20261120" >> "$OUT/github_files.txt" || true
find report -maxdepth 2 -type f \( -name "*.svg" -o -name "*.html" \) | grep -v "/progress_" >> "$OUT/github_files.txt" || true
rsync -a --files-from="$OUT/github_files.txt" "$SRC/" "$OUT/github/"
cp "$SRC/release/README.md" "$OUT/github/README.md"; cp "$SRC/release/gitignore" "$OUT/github/.gitignore"
# VWorld 키 제거 (QGIS 프로젝트·WMS 설정에 박혀 있음)
if [[ -n "$KEY" ]]; then grep -rlF "$KEY" "$OUT/github" | while read -r f; do sed -i "s/$KEY/\${VWORLD_KEY}/g" "$f"; echo "  redacted key: ${f#$OUT/}"; done; fi

# ---------------- 2. HF model: RL 체크포인트 (유효 실험만, set_attr 버그 이전 결과 제외)
for d in rl/runs_v6/*_s[0-9] rl/runs_v5/*_s[0-9]; do
  [[ "$d" == *INVALID* || ! -f "$d/model.zip" ]] && continue
  mkdir -p "$OUT/hf_model/$d"; cp "$d"/{model.zip,eval.json} "$OUT/hf_model/$d/"; cp "$d"/hybrid_eval_*.json "$OUT/hf_model/$d/" 2>/dev/null || true; [[ -f "$d/train_log.json" ]] && cp "$d/train_log.json" "$OUT/hf_model/$d/"
done
[[ -f rl/runs_v6/diag_modes.json ]] && cp rl/runs_v6/diag_modes.json "$OUT/hf_model/rl/runs_v6/"
# WAM 하위 제어: 잔차 PPO (궤적 추종), v1 650k = 벤치마크 기준, v2 = 이어 학습(best/final + 검증 점수)
P="rl/pid_track/runs"
mkdir -p "$OUT/hf_model/$P/res_v1" "$OUT/hf_model/$P/res_v2"
cp "$P/res_v1/ppo_650000_steps.zip" "$OUT/hf_model/$P/res_v1/"
cp "$P/res_v2"/{best.zip,final.zip} "$OUT/hf_model/$P/res_v2/"; [[ -d "$P/res_v2/val" ]] && cp -r "$P/res_v2/val" "$OUT/hf_model/$P/res_v2/"
cp "$SRC/release/hf_model_README.md" "$OUT/hf_model/README.md"

# ---------------- 3. HF dataset: 지도·월드·로그·자료
H="$OUT/hf_dataset"; mkdir -p "$H"/{maps,hdmap,experiments,paper}
cp -r "$MAPS/Kookmin_carla_3d" "$H/maps/"
mkdir -p "$H/maps/Kookmin"; cp "$MAPS/Kookmin"/{lanelet2_map.osm,carla_map.xodr,carla_props.json,map_projector_info.yaml} "$H/maps/Kookmin/"
[[ $WITH_PCD == 1 ]] && cp "$MAPS/Kookmin/pointcloud_map.pcd" "$H/maps/Kookmin/"
cp sonata/hdmap/s5_vector/kookmin_hdmap_v2026-11-20.gpkg "$H/hdmap/"
cp -r sonata/hdmap/s7_lanelet/v2026-11-20 "$H/hdmap/lanelet2_v2026-11-20"; cp -r sonata/hdmap/s7_lanelet/v2026-11-20_carla "$H/hdmap/lanelet2_v2026-11-20_carla"
cp sonata/hdmap/s8_hipad/b2d_map_infos_kookmin_v2026-11-20.pkl "$H/hdmap/"
cp sonata/sonata_6cam_calib.yaml "$H/hdmap/"
mkdir -p "$H/experiments/p1" "$H/experiments/p2" "$H/experiments/p4"
cp logs/p1k*.csv "$H/experiments/p1/" 2>/dev/null || true; cp logs/p2k*.csv "$H/experiments/p2/" 2>/dev/null || true
for r in garage flat; do [[ -f logs/p4k_$r/objects.csv ]] && mkdir -p "$H/experiments/p4/$r" && cp logs/p4k_$r/objects.csv "$H/experiments/p4/$r/"; done
cp logs/p4_summary_k*.txt "$H/experiments/p4/" 2>/dev/null || true
for c in carla_rl carla_rl_shield carla_rl_road carla_rl_hybrid carla_rl_final carla_rl_final_bikefix; do   # CARLA 폐루프: 기존 → 경계 보호 → 연석 재학습 → 하이브리드 → 최종(인지 오차)
  [[ -d logs/$c ]] && mkdir -p "$H/experiments/$c" && cp logs/$c/*.csv "$H/experiments/$c/" 2>/dev/null || true
done
cp sonata/hdmap/paper/kookmin_hdmap_stages.pdf sonata/hdmap/paper/stats*.json "$H/paper/"
cp report/kookmin_hdmap_rl_presentation.pdf "$H/paper/"
# 시험 보고서 결과(2D·CARLA, 정책별) + 궤적 추종 벤치마크 + WAM B2D 폐루프(평가기 checkpoint · 틱별 제어 기록, 영상·이미지 제외)
mkdir -p "$H/experiments/test_report"; cp -r report/test_report/results "$H/experiments/test_report/"
mkdir -p "$H/experiments/pid_track"; for d in rl/pid_track/results/cmp_*; do [[ -f $d/episodes.json ]] && mkdir -p "$H/experiments/pid_track/$(basename $d)" && cp $d/*.json "$H/experiments/pid_track/$(basename $d)/"; done
for d in rl/wam_cl/runs/*/; do n=$(basename $d); case $n in _*|rec*) continue;; esac; mkdir -p "$H/experiments/wam_cl/$n"
  cp $d/ckpt.json "$H/experiments/wam_cl/$n/" 2>/dev/null || true; cp $d/save/ctrl_*.npz "$H/experiments/wam_cl/$n/" 2>/dev/null || true; done
cp rl/wam_cl/runs/joint_bench.jsonl "$H/experiments/wam_cl/" 2>/dev/null || true   # 교사·학생 동시 실행 ms/틱
cp "$SRC/release/hf_dataset_README.md" "$H/README.md"

# ---------------- 3b. 개인 경로 익명화 (/home/<사용자> → /home/user) + 라이선스
for d in github hf_model hf_dataset; do
  U="$(basename "$HOME")"
  grep -rIlF "$U" "$OUT/$d" 2>/dev/null | while read -r f; do
    sed -i -e "s#$HOME#/home/user#g" -e "s#-home-$U-#-home-user-#g" -e "s#saveUser=\"$U\"#saveUser=\"user\"#g" -e "s#saveUserFull=\"$U\"#saveUserFull=\"user\"#g" -e "s#<author>$U</author>#<author></author>#g" "$f"; done || true
done
cp "$SRC/release/LICENSE" "$OUT/github/LICENSE"; cp "$SRC/release/LICENSE" "$OUT/hf_model/LICENSE"; cp "$SRC/release/LICENSE_DATA.md" "$OUT/hf_dataset/LICENSE.md"

# ---------------- 4. 비밀 검사
fail=0
for d in github hf_model hf_dataset; do
  if [[ -n "$KEY" ]] && grep -rqF "$KEY" "$OUT/$d"; then echo "!! VWorld key found in $d"; grep -rlF "$KEY" "$OUT/$d"; fail=1; fi
  if grep -rIliE "$(basename "$HOME")" "$OUT/$d" 2>/dev/null | head -5 | grep -q .; then echo "!! user name found in $d"; grep -rIliE "$(basename "$HOME")" "$OUT/$d" | head; fail=1; fi
  if [[ -n "${PRIVATE_EMAIL:-}" ]] && grep -rIqF "$PRIVATE_EMAIL" "$OUT/$d"; then echo "!! private email in $d"; fail=1; fi
  if grep -rIlE '(hf_[A-Za-z0-9]{30,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY)' "$OUT/$d" 2>/dev/null; then echo "!! token-like pattern in $d"; fail=1; fi
done
du -sh "$OUT"/github "$OUT"/hf_model "$OUT"/hf_dataset
echo "files: github $(find "$OUT/github" -type f | wc -l), hf_model $(find "$OUT/hf_model" -type f | wc -l), hf_dataset $(find "$OUT/hf_dataset" -type f | wc -l)"
[[ $fail == 0 ]] && echo "secret scan: clean" || { echo "secret scan: FAILED — 업로드 금지"; exit 1; }
