# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습" — 새 파일. 언어 + DN 2단계 = LaQ-AD 최종 2단계
#   ../../../v2_teacher/stage2/train_e3_nuim.py(1 GPU × batch 8 × 누적 6, 35,160 iter, EMA)와 모든 값이 같고 시작 가중치·실행 이름만 다르다.
#   DN 은 1단계 학습 전용이라 여기에는 없다(1단계 DN 체크포인트의 state_dict 키·모양 = DN 없는 1단계와 같다 — 문서 §3).
#   시작 가중치 = 언어 + DN 1단계 EMA(체인이 results/hipad_nusc_dnfinal_lang_stage1_final_ema.pth 링크를 만든다).
_base_ = ["../../../v2_teacher/stage2/train_e3_nuim.py"]
load_from = "./results/hipad_nusc_dnfinal_lang_stage1_final_ema.pth"
run_name = "hipad_nusc_dnfinal_lang_stage2_ddp1"
