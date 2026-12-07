#!/bin/bash
# 호스트에서 한 줄로: 컨테이너 안 시험(run_tests.sh) → 호스트 PDF(build_report.py)
#   bash report/test_report/make_report.sh <정책 폴더 이름> [태그]     (환경 변수는 run_tests.sh 참고, BUILD_ONLY=1 이면 PDF만)
cd "$(dirname "$0")/../.."
NAME=$1; TAG=${2:-$1}
if [ "${BUILD_ONLY:-0}" != 1 ]; then
  ENVS=""; for v in N CARLA LOAD EPS SITES DENSE PID MAP MODEL_ZIP; do [ -n "${!v}" ] && ENVS="$ENVS $v=${!v}"; done
  docker compose exec -T sv bash -ic "cd /workspace/sv && env $ENVS bash report/test_report/run_tests.sh $NAME $TAG" || exit 1
fi
python3 report/test_report/build_report.py $TAG --ref ${REF:-final_s0}
