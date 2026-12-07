# HD map → HiP-AD 학습 데이터 변환 (결정 사항)

작성: 2026-11-20. 사용자가 정한 변환 흐름과 규칙을 기록한다. 지도 제작 파이프라인(0~7단계)은 `claude/hdmap-pipeline.md`.

## 변환 흐름

1. 카메라 timestamp에 맞춰 GLIM pose를 보간해서 프레임마다 ego pose를 구한다.
2. 프레임마다 ego 주변(x ±15 m, y ±30 m, MapTR 기준)을 잘라내 ego 좌표로 변환한다.
3. 클래스를 매핑한다.
   - lane_divider → divider
   - road_boundary → boundary
   - crosswalk → ped_crossing
   - stop_line 은 확장 클래스로 둔다.
4. polyline 을 20점 고정 간격으로 resample 해서 info pkl 의 `map_annos` 에 저장한다.

## 주의: 맵만으로는 HiP-AD 전체 학습이 안 된다

추가로 필요한 것:
- 서라운드 카메라 이미지와 캘리브레이션 (`sonata/sonata_6cam_calib.yaml`, bag 의 /cam0~5)
- ego 미래 궤적과 주행 명령 — GLIM trajectory 에서 만든다.
- 3D box 와 track id — 별도로 auto label 해야 하고, 가장 손이 많이 든다.

## 버전 규칙

- 맵 데이터는 검수 일자를 버전으로 붙여 저장한다 (예: `kookmin_hdmap_v2026-11-20.gpkg`).
- 재검수한 영역은 해당 영역에 걸리는 프레임만 다시 생성한다.
