# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습 지금 시작"(11-27) — 새 파일. 설계 docs/nusc_dn_final_20261127.md.
#   언어 + DN 1단계 = LaQ-AD 최종 1단계(../../../v2_teacher/stage1/train_e3_nuim_ddp4.py: E3 과제별 FFN·norm, nuImages R50, 100 에폭,
#   GPU 4 × batch 16, lr 4e-4, EMA 0.9998/2,000)를 그대로 상속하고 검출 DN 만 켠다. DN 값은 통과한 관문 갈래 B
#   (../../../v2_teacher/stage1/dn_gate/arm_on.py)와 같다: SparseOneDecoderDN · DNInstanceBank · SparseBox3DTargetDN
#   (그룹 5 · 시간 그룹 3 · max_dn_gt 32 · 음성 DN · 잡음 척도 = 상속 config 의 값). 매개변수 수·state_dict 키는 같다
#   → 2단계·MCMC·평가 config 는 DN 없이 이 가중치를 그대로 읽는다(DN 은 학습 전용, eval 은 부모 forward).
#   관문과 다른 점(정당화, 문서 §2): 관문은 E0(공유 FFN)·525 장면·6 에폭·EMA 없음이었다. 여기서는 최종 레시피(E3·700 장면·100 에폭·EMA).
_base_ = ["../../../v2_teacher/stage1/train_e3_nuim_ddp4.py"]
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDN",
    det_denoising=dict(enabled=True),
    det_instance_bank=dict(type="DNInstanceBank"),
    det_sampler=dict(type="SparseBox3DTargetDN", num_dn_groups=5, num_temp_dn_groups=3),
)))
custom_imports = dict(imports=["tools.det_dn_register"], allow_failed_imports=False)
run_name = "hipad_nusc_dnfinal_lang_stage1_ddp4"
