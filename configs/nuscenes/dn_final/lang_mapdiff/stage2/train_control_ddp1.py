# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 대조 C 2단계 = ../../lang/stage2/train_ddp1.py 와 시작 가중치·이름만 다르다.
_base_ = ["../../lang/stage2/train_ddp1.py"]
load_from = "./results/hipad_nusc_dnfinal_lang_ftctl_stage1_final_ema.pth"
run_name = "hipad_nusc_dnfinal_lang_ftctl_stage2_ddp1"
