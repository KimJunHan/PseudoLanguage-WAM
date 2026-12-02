# 수정(2026-11-24): 사용자 지시 "nuScenes 인지 짧은 2단계 시험" — 새 config. 갈래 (2) 레이더 증류 + 지도 분류 증류 가중치 0.33.
#   ./arm1_rdistill.py 와 w_map_cls 하나만 다르다: 0.02 → 0.33.
#   근거(사전 규칙): 검출 분류 증류/GT 가중치 비 0.66 / 2.0(GT 검출 분류 가중치) = 0.33 을 지도 GT 분류 가중치 1.0 에 그대로 적용.
#   종전 0.02 는 "증류 항 크기 = GT 손실 크기 × 0.5" 맞춤 결과였는데, 학생 지도 분류가 train 에서 거의 수렴(GT 0.14)해 지도 점수가
#   교사가 아닌 GT 정합만 따라가고 위치만 교사를 따라가는 불균형이 생겼다(divider AP .565 → .542 관찰).
_base_ = ["./arm1_rdistill.py"]
model = dict(distill_loss=dict(w_map_cls=0.33))
run_name = "pilot6k_nusc_s2_arm2_rdistill_mapcls033"
