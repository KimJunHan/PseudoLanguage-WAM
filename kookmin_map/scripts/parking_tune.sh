#!/bin/bash
# 지하주차장 지도(*parking*) 전용 Autoware 설정 조정 — apply | restore   (run_psim.sh / run_autoware.sh 가 자동 호출)
#  1) behavior_path 정적 주행가능영역 확장 OFFSET m: 통로 차선(2.75 m)만으로는 교차점 회전 때 차량 모서리가
#     주행가능영역 밖으로 나가 path_optimizer 가 정지점을 넣음.
#  2) freespace_planner th_arrived_distance_m 0.5 → ARRIVED m: CARLA 에서는 전진→후진 전환점 앞에서 제어가 0.5–0.8 m
#     옆으로 벗어난 채 멈춰, 플래너가 다음(후진) 구간으로 넘어가지 않고 교착 (2026-11-24). course-out(1.0 m) 이하로.
#  3) freespace waypoints_velocity 5 → WP_VEL km/h: CARLA 후진 추종이 5 km/h 에선 0.8 m·16° 어긋나 칸에 못 맞춤.
#  4) mission_planner check_footprint_inside_lanes true → false: 층 레이어를 바꿔 가며 구간별 경로를 줄 때(map_layer_manager)
#     경사로 접합부 목표에서 'Goal's footprint exceeds lane' 으로 경로가 비는 것 방지 (2026-11-27).
#  5) 종방향 PID max_pitch_rad ±0.1 → ±PITCH, max_acc 3 → MAX_ACC: 새 bag 의 B1↔B2 경사로가 7–13 m 에 3–4 m (평균 30–40%)라
#     경사 보상이 0.1 rad(≈10%)에서 잘려 오르막을 못 오름 (2026-11-27). psim 경사 시뮬레이션은 켜 둔다
#     (끄면 제어기 경사 보상만 남아 내리막에서 음의 가속 → 정지). 경사로를 다시 측정하면 되돌릴 것.
#     slope_source → raw_pitch: freespace 주차 궤적은 z 가 평평해 궤적 기준 경사 보상이 0 → 경사로 끝에서 주차 시작 시 못 움직임.
# 원본은 *.orig 로 보관, restore 로 복구.
C=/opt/autoware/share/autoware_launch/config/planning/scenario_planning
F1=$C/lane_driving/behavior_planning/behavior_path_planner/drivable_area_expansion.param.yaml
F2=$(find $C/parking -name "freespace_planner.param.yaml" | head -1)
F3=/opt/autoware/share/autoware_launch/config/planning/mission_planning/mission_planner/mission_planner.param.yaml
F4=/opt/autoware/share/autoware_launch/config/control/trajectory_follower/longitudinal/pid.param.yaml
OFFSET=${OFFSET:-0.8}; ARRIVED=${ARRIVED:-1.0}; WP_VEL=${WP_VEL:-3.0}; PITCH=${PITCH:-0.35}; MAX_ACC=${MAX_ACC:-4.0}
case "$1" in
  apply)   for f in $F1 $F2 $F3 $F4; do [ -f $f.orig ] || cp $f $f.orig; done
           sed -e "s/drivable_area_right_bound_offset: .*/drivable_area_right_bound_offset: $OFFSET/" -e "s/drivable_area_left_bound_offset: .*/drivable_area_left_bound_offset: $OFFSET/" $F1.orig > $F1
           sed -e "s/th_arrived_distance_m: .*/th_arrived_distance_m: $ARRIVED/" -e "s/waypoints_velocity: .*/waypoints_velocity: $WP_VEL/" $F2.orig > $F2
           sed -e "s/check_footprint_inside_lanes: .*/check_footprint_inside_lanes: false/" $F3.orig > $F3
           sed -e "s/max_pitch_rad: .*/max_pitch_rad: $PITCH/" -e "s/min_pitch_rad: .*/min_pitch_rad: -$PITCH/" -e "s/^\(    \)max_acc: .*/\1max_acc: $MAX_ACC/" -e "s/slope_source: .*/slope_source: \"raw_pitch\"/" $F4.orig > $F4
           echo "parking_tune applied (drivable offset $OFFSET m, freespace arrived $ARRIVED m, speed $WP_VEL km/h, goal footprint check off, pitch comp ±$PITCH rad, max_acc $MAX_ACC, slope raw_pitch)";;
  restore) for f in $F1 $F2 $F3 $F4; do [ -f $f.orig ] && cp $f.orig $f; done; echo "parking_tune restored";;
  *) echo "usage: $0 apply|restore"; exit 1;;
esac
