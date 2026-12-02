# 수정(2026-11-26): 사용자 지시 "DN 관문" — 갈래 B(DN 켬). ./arm_off.py 와 검출 DN 만 다르다(문서 docs/nusc_dn_gate_20261126.md).
#   - 디코더 SparseOneDecoderDN(부모 forward 그대로 + DN 쿼리 별도 통과, 마스크 없이 누설 불가 — models/decoder/denoising/decoder_dn.py)
#   - 검출 은행 DNInstanceBank(시간 DN 캐시를 은행 상태로 — 스트림 그룹·초기화와 함께 움직임)
#   - 정답 SparseBox3DTargetDN: Sparse4D v3 기본값 그룹 5·시간 그룹 3·잡음 척도(이미 config 에 있던 dn_noise_scale)·max_dn_gt 32·음성 DN 켬
#   매개변수는 늘지 않는다(state_dict 동일) → 평가 config 는 두 갈래 같다(../test_e0_ddp4.py).
_base_ = ["./arm_off.py"]
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDN",
    det_denoising=dict(enabled=True),
    det_instance_bank=dict(type="DNInstanceBank"),
    det_sampler=dict(type="SparseBox3DTargetDN", num_dn_groups=5, num_temp_dn_groups=3),
)))
run_name = "hipad_nusc_dn_gate_on"
