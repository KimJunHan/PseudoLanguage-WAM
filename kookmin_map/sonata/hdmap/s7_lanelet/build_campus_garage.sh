#!/bin/bash
# 교내 + 지하 1·2·3층 합친 지도 → ~/autoware_data/maps/Kookmin_campus_garage (+ layers/)  (sv 컨테이너 안)
#   B1·B2: 2026-11-26 bag (sonata/hdmap/ug2/B?/map), B3: 첫 bag 지하주차장(Kookmin_parking, 높이를 B2 − 3.9 m 로 다시 잡음)
set -e; cd /workspace/sv/sonata/hdmap; M=/root/autoware_data/maps; S=s7_lanelet; W=/tmp/cg; rm -rf $W; mkdir -p $W
source /opt/ros/humble/setup.bash >/dev/null 2>&1; source /opt/autoware/setup.bash >/dev/null 2>&1; source /opt/hipad-venv/bin/activate
OUT=${OUT:-$M/Kookmin_campus_garage}; B3_ELE=${B3_ELE:--20.4}; STREET=${STREET:--13.0}
python3 $S/prep_floor.py ug2/B1/map $W/B1 B1
python3 $S/extend_ramp.py $W/B1 $M/Kookmin_parking B1_ --street_ele $STREET   # 새 bag 은 출입구 앞에서 시작 → 첫 bag 진입·진출로 r5 까지
python3 $S/prep_floor.py ug2/B2/map $W/B2 B2 --linear_ramp   # 궤적 z 의 급경사(최대 54%) 제거
python3 $S/prep_floor.py $M/Kookmin_parking $W/B3 B3 --floor_ele $B3_ELE --street_ele $STREET
for F in B1 B2 B3; do python3 $S/add_stall_exits.py $W/$F ${F}_; done   # 주차면 → 통로 출차 lanelet (주차면에서 출발하는 경로)
python3 $S/merge_campus_parking.py $M/Kookmin $W/B1 $W/m1 --prefix B1_ | grep -E "진입|진출|saved"
python3 $S/merge_campus_parking.py $W/m1 $W/B2 $W/m2 --prefix B2_ --host B1_   # 2층 경사로는 1층 통로에서 시작·끝 | grep -E "진입|진출|saved"
python3 $S/merge_campus_parking.py $W/m2 $W/B3 $OUT --prefix B3_ | grep -E "진입|진출|saved"
python3 $S/linear_ramps.py $OUT B2   # B1↔B2 경사로를 25 m 이상 일정 경사로
python3 $S/b3_under_b2.py $OUT   # B3 는 B2 아래: B1↔B2 경사로 평면 형상을 한 층 아래로 복사
python3 $S/linear_ramps.py $OUT B3   # 복사한 B2↔B3 경사로도 25 m 이상 일정 경사로
python3 s8_layers/make_layers.py $OUT | tail -1
