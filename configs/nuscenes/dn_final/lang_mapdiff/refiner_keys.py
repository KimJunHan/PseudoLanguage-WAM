# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. 지도 정제기 설정(관문 configs/nuscenes/v2_teacher/stage1/map_diff_gate/arm_lang.py 와 같은 값).
#   이 파일은 다른 config 가 _base_ 로 섞어 쓰는 조각이다(단독 학습 config 아님). 값은 관문에서 측정 전 고정한 것 그대로(튜닝 없음).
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
