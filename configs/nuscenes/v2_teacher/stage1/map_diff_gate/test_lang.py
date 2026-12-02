# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산 정제 관문" — 갈래 L 평가 config. ../test_e0_ddp4.py(끔 갈래 평가 config)에 정제기만 더한다.
#   정제기 설정은 ./arm_lang.py 와 같아야 한다(tools/verify_mapdiff/test_map_diffusion.py 가 Config 로 비교).
_base_ = ["../test_e0_ddp4.py"]
map_refiner = dict(
    type="MapLangDiffusionRefiner",
    teacher_mode="on",
    embed_dims=256, num_heads=8, num_layers=2, num_cls=3, num_sample=20, roi_size=(30, 60),
    T=1000, T_trunc=50, t_star=20, infer_steps=(20, 10, 0), num_noise_groups=2,
    qwen_hidden_dim=1536, proj_hidden=512, gate_init=0.0, ffn_dims=512,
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
custom_imports = dict(imports=["tools.map_diffusion_register"], allow_failed_imports=False)
run_name = "hipad_nusc_mapdiff_gate_lang_test"
