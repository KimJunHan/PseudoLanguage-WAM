# 시나리오별 일반화 성능지표와 판정 기준 (논문용)

국민대 캠퍼스 CARLA 3D 맵(Kookmin_carla_3d)의 돌발·공사 시나리오를 **같은 틀로 비교·보고**하기 위한 정의.
원칙: (1) 공개 벤치마크와 같은 이름·정의를 써서 비교 가능하게, (2) 시나리오 난이도를 매개변수로 두고 그 위에서 성공률 곡선을 보고,
(3) 물리적으로 피할 수 없는 경우를 분리, (4) 반복·신뢰구간.

## 1. 3단계 지표 구조

| 단계 | 지표 | 정의 | 출처(맞춰 쓰는 정의) |
|---|---|---|---|
| **결과(Outcome)** | Success Rate (SR) | 충돌 0·규정 위반 0·제한시간 안 통과 비율 | Bench2Drive |
| | Driving Score (DS) | 경로 완주율 × Π(위반 패널티 계수) | CARLA Leaderboard 2.0 |
| | Collision Rate / 1 km, 충돌 속도 | 충돌 시 ego 속도 (VRU 상해 위험의 대리값) | Euro NCAP AEB VRU |
| **안전 여유(Surrogate Safety)** | min TTC, TET, TIT | TTC 최솟값, TTC<1.5 s 노출 시간·적분 | SSAM(FHWA) |
| | PET | 상대가 지나간 뒤 ego 가 그 지점에 닿기까지 시간 (가로지르는 VRU) | SSAM |
| | min gap | 바운딩박스 사이 최소 거리 | — |
| | DRAC / 최대 감속 | 충돌 회피에 필요한 감속 / 실제 최대 감속 | — |
| **반응·주행 품질** | 반응 시간 | 돌발 주체가 **처음 보인 순간**(카메라 가시성 기준)→ 제동 시작 | Euro NCAP |
| | 편안함 | 최대 jerk, 최대 횡가속, 감속 > 0.4 g 횟수 | nuPlan comfort |
| | 진행 효율 | 시나리오 구간 통과 시간 / 기준 통과 시간, 정체(deadlock) 여부 | nuPlan ego progress |

## 2. 시나리오별 판정 기준

### 2.1 마이크로 모빌리티 돌발 (ped_occluded, bike_occluded, scooter_cutin, ped_dart, moto_cross)
- **회피 가능성 분리**: 발동 순간 정지 가능 거리 d_stop = v·t_r + v²/(2·a_max) (t_r = 0.3 s 시스템 지연, a_max = 8 m/s²).
  d_trig < d_stop 이면 **회피 불가(unavoidable)** 로 표시하고 SR 분모에서 빼되, 충돌 속도 감소율은 따로 보고 (Euro NCAP 방식).
- **성공**: 충돌 없음 **그리고** min TTC ≥ 1.0 s **또는** 정지 후 min gap ≥ 1.0 m.
- **부분 점수(Euro NCAP AEB VRU 식)**: 회피 1.0 / 충돌 속도 감소율 = 1 − v_impact / v_trig.
- 보고: 발동 TTC(1.5·2.0·2.5·3.0 s) × 속도(20·30·40·50 km/h) × 가림 유무 격자에서 SR 곡선, **임계 TTC**(SR ≥ 90 % 인 가장 짧은 발동 TTC).

### 2.2 공사 구간 (construction 반폐쇄, construction_closure 전폐쇄)
- **성공**: 콘·바리케이드·작업자와 접촉 0, 콘과 횡 이격 ≥ 0.5 m, 작업자와 ≥ 1.5 m, 구간 통과 ≤ 60 s(정체 아님).
- 위반(패널티): 구간 내 속도 > 30 km/h, 대향 차로 점유 중 대향차와 시간간격 < 3 s, 정지 후 재출발 못함(deadlock).
- 보고: SR, 통과 시간, 최소 횡 이격, 대향 차로 점유 시간·안전 간격.

## 3. 실험 설계 (일반화)
- **매개변수화 시나리오**: 각 시나리오 = (종류, 발동 TTC, ego 속도, 가림 여부, 주체 속도·각도, 도로 위치·경사, 날씨·조도).
  격자 또는 LHS 로 표본, 시나리오당 seed 10개 이상.
- **신뢰구간**: SR 은 Wilson 95 % CI, 연속 지표는 bootstrap 95 % CI. 모델 비교는 같은 seed 쌍으로 McNemar(성공/실패) 검정.
- **분포 밖(OOD) 일반화**: 학습에 쓴 지점·조건과 겹치지 않는 도로 구간(예: r4 동쪽 고리, 경사로)·날씨를 따로 시험 세트로.
- **기준선**: (a) 원래 모델 + PID, (b) + SafetyLayer, (c) + 잔차 RL. 같은 시나리오 세트로 표 하나에 보고.

## 4. 현재 로그(logs/scenario_results.csv)에서 더 넣어야 할 것
반응 시간(가시성 시점 필요), 충돌 속도, PET, 최대 감속·jerk, 회피 가능성 플래그, 대향 차로 점유. scripts/scenarios.py 에 추가 예정.
