# 수정(2026-11-12): 사용자 결정 "둘 다 차례로" 중 (B) — 인지 고정 없이 splat 학습(나·다)만 넣은 2단계(새 파일).
#   목적: 이번 최종(인지 고정 + splat) 2단계 퇴보(L2 0.633/0.602 m vs 이전 최종 0.518 m)의 원인 중 "splat 학습" 몫만 따로 본다.
#   ./train_e3_nuim.py(이전 최종 2단계, results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim 저장 config 와 전개 결과 동일 확인)와
#   모델 구조·데이터·손실·lr·lr 배수·일정·fp16·배치(1 GPU, 8 × 누적 6)·35,160 micro-iter·EMA(0.9985, ramp 267)·load_from(1단계 EMA)·
#   FreezeParamsHook 없음(인지도 학습)이 같고 아래만 다르다.
#   (나) plan_diffusion noise_mode="splat", splat_sigma=None,
#   (다) plan_splat_loss(VAD 가중치 그대로) — 두 블록은 ./train_e3_nuim_frozen_percep_splat.py 의 model 블록을 글자 그대로 복사.
#   매개변수를 추가하지 않는다(state_dict 동일). 평가 config = ./test_e3_nuim_splat.py(나 + 가).
_base_ = ["./train_e3_nuim.py"]

# 수정(2026-11-12): ./train_e3_nuim_frozen_percep_splat.py 와 같은 나·다 블록(글자 그대로)
model = dict(head=dict(onedecoder_head=dict(
    plan_diffusion=dict(noise_mode="splat", splat_sigma=None),   # None → search_radius/2 = 1.75 m
    plan_splat_loss=dict(col_weight=1.0, bound_weight=1.0, dir_weight=0.5, dir_class_ids=(1,), bound_class_ids=(2,),
                         dir_sigma=1.75, dir_static_m=1.0, dim_scale=1.1),
)))

run_name = "hipad_nusc_laq_v2_teacher_stage2_e3_nuim_splat"  # 수정(2026-11-12): 새 실행 이름(새 폴더)
