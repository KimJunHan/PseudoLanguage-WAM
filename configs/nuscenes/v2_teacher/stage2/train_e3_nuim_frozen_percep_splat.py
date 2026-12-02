# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가·나·다) 모두 적용" — 인지 고정 2단계(./train_e3_nuim_frozen_percep.py) + 나·다.
#   ./train_e3_nuim_frozen_percep.py 와 모델 구조·데이터·lr·일정·배치·EMA·동결 훅(정규식·기준 체크포인트)이 같고 아래만 다르다(매개변수 추가 없음 → state_dict 동일).
#   (나) 계획 확산 잡음 noise_mode="splat"(models/decoder/noise_t/plan_diffusion_map.py 머리 설명 (5)):
#        점수 ≥ 0.4 차선 폴리라인 점을 점수 가중 Gaussian(접선 폭 = 점 간격, 법선 폭 σ⊥ = search_radius/2 = 1.75 m)으로 펼쳐
#        구조 텐서 방향·합집합 확률 α 로 Σ = αΣ_aligned + (1−α)Σ_ego 혼합(29/13 m 크기 그대로), 경계 하드 자르기 → 경계 Gaussian 단면 투과율 감쇠.
#   (다) splat 계획 손실 plan_splat_loss(models/decoder/unified_decoder.py loss_plan_splat): 감독 모드 궤적 대 정답 물체 미래(유효 마스크 가중)·
#        정답 경계·정답 구분선 Gaussian. 가중치 = VAD(Jiang et al., ICCV 2023) VAD_base_e2e.py 의 loss_plan_col 1.0 / loss_plan_bound 1.0 /
#        loss_plan_dir 0.5 그대로(조정 없음). dir_static_m 1.0 = VAD plan_map_dir_loss 의 정지 문턱(traj_dis < 1.0).
#        dir_sigma 1.75 = (나) 의 σ⊥ 와 같은 값(search_radius 3.5 m / 2). dim_scale 1.1 = 계획 디코더 rescore 의 자차 박스 배율.
#        dir_class_ids (1,) = divider(VAD 방향 손실과 같은 클래스), bound_class_ids (2,) = boundary(VAD 경계 손실과 같은 클래스).
#   (가) 는 추론 전용(./test_e3_nuim_splat.py) — 학습 forward 에는 계획 후처리가 없다.
#   동결: 새 손실·잡음은 계획 출력에만 붙고 매개변수를 만들지 않는다 → FreezeParamsHook 정규식·기준 그대로(동결 매개변수는 requires_grad=False 유지).
_base_ = ["./train_e3_nuim_frozen_percep.py"]

model = dict(head=dict(onedecoder_head=dict(
    plan_diffusion=dict(noise_mode="splat", splat_sigma=None),   # None → search_radius/2 = 1.75 m
    plan_splat_loss=dict(col_weight=1.0, bound_weight=1.0, dir_weight=0.5, dir_class_ids=(1,), bound_class_ids=(2,),
                         dir_sigma=1.75, dir_static_m=1.0, dim_scale=1.1),
)))

run_name = "hipad_nusc_laq_v2_teacher_stage2_e3_nuim_frozenpercep_splat"
