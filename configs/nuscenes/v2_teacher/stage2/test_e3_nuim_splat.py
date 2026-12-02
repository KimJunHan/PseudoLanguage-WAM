# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가·나·다) 모두 적용" — splat 학습(./train_e3_nuim_frozen_percep_splat.py,
#   ./mcmc_sft_frozenpercep_splat/sft_mcmc.py) 평가 config. ./test_e3_nuim.py 와 같고 아래만 다르다.
#   (나) 추론 확산 잡음도 학습과 같은 noise_mode="splat"(고정 시드 잡음 위 같은 규칙).
#   (가) 계획 rescore = 선택적 점유 splatting(rescore_mode="splat", plan_decoder.py 머리 설명).
#        splat_sigma_v·splat_penalty 는 일부러 비워 둔다(None → 실행 시 오류): val 이 아닌 train 분할에서 tools/select_splat_rescore.py 로
#        고른 값을 --cfg-options model.head.onedecoder_head.plan_decoder.splat_sigma_v=… …splat_penalty=… 로 넘긴다
#        (체인 scripts/nuscenes/chain_frozen_percep_splat_g0_20261110.sh). 선택 결과가 "box" 면 rescore_mode=box 를 넘긴다.
#   (다) 는 학습 손실이라 평가에 영향 없음(넣지 않음).
_base_ = ["./test_e3_nuim.py"]

model = dict(head=dict(onedecoder_head=dict(
    plan_diffusion=dict(noise_mode="splat", splat_sigma=None),
    plan_decoder=dict(rescore_mode="splat", splat_sigma_v=None, splat_penalty=None),
)))

run_name = "hipad_nusc_laq_v2_teacher_stage2_e3_nuim_frozenpercep_splat"
