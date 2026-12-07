#!/bin/bash
# HiP-AD 저장소의 bench2drive(leaderboard·scenario_runner·tools)를 B2D_DIR 로 복사해 py3.10 호환 패치를 적용한다.
# (원본은 py3.7 기준: Element.getchildren() 은 py3.9 에서 제거됨. 이미지 안 원본은 건드리지 않는다.)
set -e
SRC=${HIPAD_ROOT:-/opt/HiP-AD}/bench2drive
DST=${1:-/tmp/b2d}
rm -rf "$DST" && cp -r "$SRC" "$DST"
for f in leaderboard/leaderboard/utils/route_parser.py scenario_runner/srunner/tools/route_parser.py \
         scenario_runner/srunner/tools/scenario_parser.py; do
    grep -q "scenario.getchildren()" "$DST/$f" || { echo "패치 대상 없음: $f"; exit 1; }
    sed -i 's/scenario\.getchildren()/list(scenario)/' "$DST/$f"
done
echo "$DST"
