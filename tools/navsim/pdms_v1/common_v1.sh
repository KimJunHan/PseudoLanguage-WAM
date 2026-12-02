# 수정(2026-11-16): navsim v1.1 PDMS 채점 공통 환경(source 해서 쓴다). navsim env(editable = v2 navsim_ref)는 바꾸지 않고
#   PYTHONPATH 앞자리에 v1.1 작업 트리를 둬서 navsim 패키지를 v1.1 로 가린다(easy-install.pth 는 PYTHONPATH 뒤에 붙는다).
#   선행: source scripts/navsim/navsim_env.sh (NAVSIM_PY, OPENSCENE_DATA_ROOT, NUPLAN_MAPS_ROOT, NAVSIM_EXP_ROOT, OPENBLAS_CORETYPE)
PDMS_V1_HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export NAVSIM_V1_ROOT=${NAVSIM_V1_ROOT:-/home1/irteam/data-vol1/src/navsim_v1_1}
: "${NAVSIM_PY:?source scripts/navsim/navsim_env.sh 먼저}" "${OPENSCENE_DATA_ROOT:?}" "${NUPLAN_MAPS_ROOT:?}" "${NAVSIM_EXP_ROOT:?}"
[ "${OPENBLAS_CORETYPE:-}" = SkylakeX ] || { echo "[중단] OPENBLAS_CORETYPE=SkylakeX 가 아니다(navsim_env.sh 주석: 기본 커널은 틀린 DGEMM)"; exit 1; }
[ -z "${CUDA_VISIBLE_DEVICES-x}" ] || { echo "[중단] CUDA_VISIBLE_DEVICES 가 빈 값이 아니다(CPU 전용)"; exit 1; }
[ "$(git -C "$NAVSIM_V1_ROOT" rev-parse HEAD)" = 3e8291bfa89ff247231e0227778840cd0a036896 ] \
  || { echo "[중단] $NAVSIM_V1_ROOT 가 origin/v1.1(3e8291b) 이 아니다"; exit 1; }
[ -z "$(git -C "$NAVSIM_V1_ROOT" status --porcelain --untracked-files=no)" ] || { echo "[중단] v1.1 작업 트리에 수정된 파일이 있다"; exit 1; }
export PYTHONPATH="$NAVSIM_V1_ROOT:$PDMS_V1_HERE"
THREADS=${THREADS:-16}
[ "$THREADS" -ge 1 ] && [ "$THREADS" -le 16 ] || { echo "[중단] THREADS=$THREADS (1~16)"; exit 1; }
# 로드된 navsim 이 v1.1 인지 확인
got=$("$NAVSIM_PY" -c 'import navsim,os;print(os.path.realpath(os.path.dirname(navsim.__file__)))')
[ "$got" = "$(realpath "$NAVSIM_V1_ROOT")/navsim" ] || { echo "[중단] navsim 이 v1.1 이 아니다: $got"; exit 1; }
# split → scene_filter yaml (navtest 는 v1.1 원본, 그 밖은 이 폴더 hydra/ 의 스모크 분할)
pdms_v1_filter_yaml() {
  local s=$1 f="$NAVSIM_V1_ROOT/navsim/planning/script/config/common/train_test_split/scene_filter/$1.yaml"
  [ -f "$f" ] || f="$PDMS_V1_HERE/hydra/train_test_split/scene_filter/$s.yaml"
  [ -f "$f" ] || { echo "[중단] scene_filter 없음: $s" >&2; return 1; }
  echo "$f"
}
# 지표 캐시 목록(metadata/*.csv, devkit 과 같이 첫 csv)이 scene_filter token 을 모두 갖고 경로가 실제로 있는지
pdms_v1_check_cache() {
  "$NAVSIM_PY" -I - "$1" "$2" <<'EOF'
import sys, glob, os, yaml
cache, fy = sys.argv[1], sys.argv[2]
fs = sorted(f for f in glob.glob(os.path.join(cache, "metadata", "*")) if ".csv" in f)
if len(fs) != 1:
    sys.exit(f"[중단] metadata csv 가 {len(fs)} 개 ({cache}/metadata) — 정확히 1 개여야 한다")
paths = open(fs[0]).read().splitlines()[1:]
toks = [p.split("/")[-2] for p in paths]
want = set(yaml.safe_load(open(fy))["tokens"])
miss = want - set(toks)
gone = [p for p in paths if not os.path.exists(p)]
dup = len(toks) - len(set(toks))
if miss or gone or dup:
    sys.exit(f"[중단] 캐시 누락 token {len(miss)}, 없는 경로 {len(gone)}, 중복 {dup} ({cache})")
print(f"[캐시 확인] {cache}: 기대 token {len(want)} 전부 있음 (목록 {len(paths)})")
EOF
}
