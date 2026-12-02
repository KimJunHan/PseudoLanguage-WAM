# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산 정제 관문" — 갈래 L(정제기 + 실제 교사 토큰). 설계·판정 docs/nusc_map_lang_diffusion_20261126.md.
#   ../dn_gate/arm_off.py(언어 1단계, 525 장면, 6 에폭, DN 끔)를 그대로 상속하고 지도 정제기만 더한다(디코더 부모 계산은 같음).
#   끔 갈래는 따로 학습하지 않는다 — DN 관문 끔 갈래(같은 config arm_off.py·같은 시드 0·1)의 결과를 그대로 쓴다(문서 §4, 측정 전 고정).
#   하이퍼파라미터(층 2·T 1000·절단 50·t_star 20·추론 20→10→0·잡음 그룹 2·손실 5/5)는 측정 전 고정, 튜닝하지 않는다.
_base_ = ["../dn_gate/arm_off.py"]
map_refiner = dict(
    type="MapLangDiffusionRefiner",
    teacher_mode="on",
    embed_dims=256, num_heads=8, num_layers=2, num_cls=3, num_sample=20, roi_size=(30, 60),
    T=1000, T_trunc=50, t_star=20, infer_steps=(20, 10, 0), num_noise_groups=2,
    qwen_hidden_dim=1536, proj_hidden=512, gate_init=0.0, ffn_dims=512,
    # 디코더 map_deformable 과 같은 설정, 잔차만 'add'(정제기 안에서 특징 차원 유지)
    deformable=dict(
        type="DeformableFeatureAggregation", embed_dims=256, num_groups=8, num_levels=4, num_cams=6, attn_drop=0.15,
        use_deformable_func=True, use_camera_embed=True, residual_mode="add",
        kps_generator=dict(type="SparsePoint3DKeyPointsGenerator", embed_dims=256, num_sample=20, num_learnable_pts=3,
                           fix_height=(0, 0.5, -0.5, 1, -1), ground_height=-1.84023)),
    anchor_encoder=dict(type="SparsePoint3DEncoder", embed_dims=256, num_sample=20, return_points_embed=True),
)
map_refiner_loss = dict(weight_real=5.0, weight_noise=5.0, beta=0.01)
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderMapDiff", map_refiner=map_refiner, map_refiner_loss=map_refiner_loss)))
custom_imports = dict(imports=["tools.det_dn_register", "tools.map_diffusion_register"], allow_failed_imports=False)
run_name = "hipad_nusc_mapdiff_gate_lang"
