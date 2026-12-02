# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 처리 T 2단계 = ./train_control_ddp1.py + 정제기 키(디코더 SparseOneDecoderMapDiff — 2단계는 DN 없음,
#   언어 + DN 2단계와 같음). 정제기는 2단계 lr(2e-5, lr_mult 없음 — 1단계에서 이미 학습된 모듈이라 다른 1단계 모듈과 같은 대우)로 함께 학습.
#   시작 가중치 = T 미세 조정 EMA(정제기 키 있음 → fresh_init 없음, 없으면 멈춤).
_base_ = ["./train_control_ddp1.py", "../refiner_keys.py"]
load_from = "./results/hipad_nusc_dnfinal_lang_mapdiff_stage1_final_ema.pth"
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderMapDiff", map_refiner={{_base_.map_refiner}}, map_refiner_loss={{_base_.map_refiner_loss}})))
custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.map_diffusion_register"], allow_failed_imports=False)
run_name = "hipad_nusc_dnfinal_lang_mapdiff_stage2_ddp1"
