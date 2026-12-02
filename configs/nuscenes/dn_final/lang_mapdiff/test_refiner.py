# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 처리 T 평가 config = 언어 최종 평가 config(../../v2_teacher/stage2/test_e3_nuim.py, 언어 + DN·대조 C 와 같음)
#   + 정제기 키(학습 config 와 같은 값; 정제기 키 없는 체크포인트는 멈춤). 대조 C 는 test_e3_nuim.py 를 그대로 쓴다.
_base_ = ["../../v2_teacher/stage2/test_e3_nuim.py", "./refiner_keys.py"]
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderMapDiff", map_refiner={{_base_.map_refiner}}, map_refiner_loss={{_base_.map_refiner_loss}})))
custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.map_diffusion_register"], allow_failed_imports=False)
run_name = "hipad_nusc_dnfinal_lang_mapdiff_test"
