# 수정(2026-11-09): NAVSIM 1단계 — gtfilt(z(-5,10) + 카메라 시야 관측 가능성 필터, lr 4e-4) 레시피에 무감독 VZ 제거를 더한 실험.
#   근거 docs/navsim_s1_divergence_20261109.md §11. (1) refine 출력 VZ = 0, (2) 앵커 인코더 vel_fc 입력을 (VX, VY) 2 차원으로
#   (자차 쿼리도 같은 인코더를 쓰지만 자차 앵커 VZ 는 상수 0 이라 영향 없음). 체크포인트 호환: vel_fc 첫 Linear 입력 3→2 → 처음부터 학습 전용.
_base_ = ["./train_e3_nuim_ddp2_gtfilt.py"]
model = dict(head=dict(onedecoder_head=dict(
    det_refine_layer=dict(vz_mode="zero"),
    det_anchor_encoder=dict(vel_dims=2),
)))
run_name = "hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0"
evaluation = dict(jsonfile_prefix="evaluation/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0")   # 검토 B (2): 평가 출력도 분리
