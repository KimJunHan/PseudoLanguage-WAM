# 수정(2026-12-01): 사용자 승인 "고칠 후보 A 진행"(12-01 09:3x) — 새 파일. 계획 L2 퇴행 분리 실험(docs/nusc_plan_l2_regression_diag_20261201.md §4 A).
#   언어 최종 2단계 ../../../v2_teacher/stage2/train_e3_nuim.py(1 GPU × batch 8 × 누적 6, 스트림 그룹 G=6, 35,160 iter, EMA every 6)와
#   모든 값이 같고 시작 가중치(언어 + DN 1단계 EMA)·실행 이름만 다르다. 언어 + DN 2단계 DDP2·G=3 판(../../lang/stage2/train_ddp2.py) 대신 이 판.
_base_ = ["../../../v2_teacher/stage2/train_e3_nuim.py"]
load_from = "./results/hipad_nusc_dnfinal_lang_stage1_final_ema.pth"
run_name = "hipad_nusc_dnfinal_lang_g6_stage2"
