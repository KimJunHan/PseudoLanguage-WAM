# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 처리 갈래 T(정제기 + 교사, 변형 A) 미세 조정.
#   ./ft_control_ddp1.py(대조 C)와 정제기 관련 키만 다르다(tools/verify_mapdiff/check_dn_mapdiff_configs.py 가 확인):
#   디코더 = SparseOneDecoderDNMapDiff(DN 그대로 + 정제기), map_refiner·map_refiner_loss(관문 값), map_refiner_fresh_init=True(정제기 없는 시작 가중치 허용),
#   정제기 lr_mult 10(= 4e-4, 관문에서 처음부터 배울 때 쓴 lr 과 같음), custom_imports.
_base_ = ["./ft_control_ddp1.py", "../refiner_keys.py"]
optimizer = dict(paramwise_cfg=dict(custom_keys={"map_refiner": dict(lr_mult=10.0)}))
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNMapDiff", map_refiner={{_base_.map_refiner}}, map_refiner_loss={{_base_.map_refiner_loss}},
    map_refiner_fresh_init=True)))
custom_imports = dict(imports=["tools.det_dn_register", "tools.map_diffusion_dn_register"], allow_failed_imports=False)
run_name = "hipad_nusc_dnfinal_lang_mapdiff_stage1_ddp1"
