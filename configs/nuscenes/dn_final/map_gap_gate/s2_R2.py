# 수정(2026-12-01): 사용자 결정 "R2 — 지도 전용 키 lr 보호" — 새 config(레시피 수정, 기여 아님). ./s2_B.py 와 아래만 다르다.
#   지도 전용 매개변수를 1단계 값에 고정(FreezeParamsHook: requires_grad=False → 기울기·Adam·weight decay 없음, EMA 평균 제외, 기준 체크포인트와
#   비트 동일 검사). lr 배수 0 과 같은 뜻이지만 AdamW 상태·weight decay 가 남지 않고 고정이 검사된다.
#   고정 = head.onedecoder_head.map_*(앵커 인코더·deformable·인스턴스 뱅크·refine), 과제별 FFN·norm layers.N.map.*,
#          gnn(층 1, 14, 27, 40, 53, 66)의 지도 그룹 attns.1, temp_gnn(층 13, 26, 39, 52, 65)의 지도 그룹 attns.1.
#   고정 안 함(공유) = 백본·넥·깊이 가지, qwen_token_attn(지도 구간 게이트는 gate 텐서의 한 조각이라 따로 고정 불가), 그 밖 전부.
#   층 번호는 2단계 operation_order 기준 — tools/map_gap/cpu_tests.py 가 operation_order·그룹 구성과 맞는지 검사한다.
#   기준 체크포인트(ref_checkpoint)는 load_from 과 같은 파일이어야 한다 — 스크립트가 --cfg-options custom_hooks.0.ref_checkpoint=... 로 준다.
_base_ = ["./s2_B.py"]
MAP_ONLY_FROZEN = (r"head\.onedecoder_head\.(?:map_|layers\.\d+\.map\.|"
                   r"layers\.(?:1|14|27|40|53|66|13|26|39|52|65)\.attns\.1\.)")
freeze_hook = dict(
    type="FreezeParamsHook",
    trainable_regex=[r"^(?!" + MAP_ONLY_FROZEN + r")"],
    trainable_ops=None,
    ref_checkpoint="SET_BY_SCRIPT/stage1_B_ckpt.pth",
    expect_frozen_prefixes=["head.onedecoder_head.map_anchor_encoder.", "head.onedecoder_head.map_deformable.",
                            "head.onedecoder_head.map_instance_bank.", "head.onedecoder_head.map_refine."],
    expect_trainable_prefixes=["img_backbone.", "img_neck.", "head.onedecoder_head.det_", "head.onedecoder_head.plan_refine.",
                               "head.onedecoder_head.qwen_token_attn."],
    frozen_alias_prefixes=[],
    priority="VERY_HIGH",
)
custom_hooks = [freeze_hook,
                dict(type="EMASidecarHook", decay=0.9985, ramp_steps=267, update_every=6, max_keep=3, priority="ABOVE_NORMAL")]
run_name = "map_gap_gate_s2_R2"
