# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 처리 T MCMC SFT = ./sft_control.py + 정제기 키, 정답 파일·시작 가중치·이름만 T 의 것.
_base_ = ["./sft_control.py", "../refiner_keys.py"]
data = dict(train=dict(plan_sft_target_file="results/mcmc_sft/dnfinal_lang_mapdiff_v23/targets_mcmc.npz"))
load_from = "./results/hipad_nusc_dnfinal_lang_mapdiff_stage2_final_ema.pth"
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderMapDiff", map_refiner={{_base_.map_refiner}}, map_refiner_loss={{_base_.map_refiner_loss}})))
custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.map_diffusion_register"], allow_failed_imports=False)
run_name = "hipad_nusc_dnfinal_lang_mapdiff_stage3_sft_mcmc"
