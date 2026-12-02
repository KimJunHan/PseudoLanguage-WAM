# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습" — 새 파일. 설계 docs/nusc_dn_final_20261127.md §5(교사 없는 기준 절제).
#   교사 없는 기준 + DN 1단계 = ./train_nodn_ddp4.py + 검출 DN(../../lang/stage1/train_ddp4.py 와 같은 DN 값). 4 행 표의 (2).
_base_ = ["./train_nodn_ddp4.py"]
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDN",
    det_denoising=dict(enabled=True),
    det_instance_bank=dict(type="DNInstanceBank"),
    det_sampler=dict(type="SparseBox3DTargetDN", num_dn_groups=5, num_temp_dn_groups=3),
)))
custom_imports = dict(imports=["tools.det_dn_register"], allow_failed_imports=False)
run_name = "hipad_nusc_dnfinal_base_dn_stage1_ddp4"
