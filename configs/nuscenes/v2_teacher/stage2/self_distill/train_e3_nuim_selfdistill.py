# 수정(2026-11-24): 사용자 지시 "언어 1단계 EMA 교사 자기 증류" — 새 config(본 학습 길이 35,160 iter).
#   기준 = LaQ-AD 2단계 ../train_e3_nuim.py. 바꾸는 것:
#   (1) model.type = LanguageSelfDistillSparseDetector(models/distill/self_distill.py) — 학생 구조·매개변수 그대로(새 매개변수 0 개).
#       동결 교사 = 학생의 시작점과 같은 언어 1단계 EMA(results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth,
#       config ../../stage1/train_e3_nuim_ddp4.py) — 카메라 + 언어 캐시 토큰 입력. 2단계 학습 중 검출·지도 예측이 1단계 예측에서 멀어지는
#       것(인지 손실)을 막는 예측 고정 항(LwF 식). 교사는 state_dict 밖(부모 설계 그대로).
#   (2) 증류 가중치·상위 K·닫힌 선 문턱은 레이더 증류(../radar_distill/train_e3_nuim_rdistill.py)와 같은 값(사전 고정).
#       "GT 대비 0.5 배" 맞춤은 쓸 수 없다: 시작점에서 학생 = 교사라 증류 손실이 0 에 가깝다.
#   (3) 데이터는 base 그대로(레이더 점 불필요 — 교사도 언어 캐시 입력). custom_imports 에 등록 모듈 추가, run_name.
#   평가·추론: ../test_e3_nuim.py(일반 SparseDetector) 그대로. 체크포인트 키는 일반 언어 2단계와 같다.
_base_ = ["../train_e3_nuim.py"]

custom_imports = dict(imports=["tools.self_distill_register", "tools.plan_diffusion_map_register"], allow_failed_imports=False)
distill_teacher = dict(
    config="configs/nuscenes/v2_teacher/stage1/train_e3_nuim_ddp4.py",
    checkpoint="results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth",
    num_stream_groups=6,   # 학생 학습 샘플러 스트림 그룹 수(= cumulative_iters 6)와 같게
)
distill_loss = dict(det_topk=100, map_topk=50, w_det_cls=0.66, w_det_box=0.45, w_map_cls=0.02, w_map_line=0.36,
                    gamma=2.0, map_closed_thr=[1.0, 0.5, 0.5], layers="all")
model = dict(type="LanguageSelfDistillSparseDetector", distill_teacher=distill_teacher, distill_loss=distill_loss)
run_name = "hipad_nusc_laq_v2_teacher_stage2_e3_nuim_selfdistill"
