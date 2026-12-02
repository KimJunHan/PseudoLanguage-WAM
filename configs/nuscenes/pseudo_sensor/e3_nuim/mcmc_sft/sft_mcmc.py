# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 MCMC SFT(3단계, 변형 B).
#   기준 = LaQ-AD 최종 ../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py(lr 2e-6 고정, 2 에폭 7,032 micro-iter(누적 6),
#   EMA 0.99251/53 update_every 6, plan_sft_key="gt_ego_plan_sft_2hz", 시드 = 실행 인자). 그 config 를 상속하고 바꾸는 것:
#   (1) 가상 센서 가지 — ../stage2/train.py 와 같은 값. train Collect 키에 "gt_ego_plan_sft_2hz" 를 넣는 것은 기준 sft_target_base.py 와 같다.
#   (2) load_from = 같은 변형의 2단계 EMA(results/hipad_nusc_pseudo_sensor_b_e3_nuim_stage2/iter_35160_ema.pth).
#   (3) 정답 파일 = 같은 변형 2단계 EMA 의 train 덤프로 같은 생성기(tools/mcmc_sft/gen_mcmc_targets.py, v2.3 설정)를 돌린 것.
_base_ = ["../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py"]

det_class_names = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
teacher_cache_root = "data/nuscenes/laq_cache"
teacher_folders = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
teacher_meta_expect = {f: dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
                       for f in teacher_folders}
teacher_loader = dict(type="LoadTeacherCacheNusc", cache_root=teacher_cache_root, folders=teacher_folders,
                      hidden_dim=1536, expect_lens=None, meta_expect=teacher_meta_expect)

custom_imports = dict(imports=["tools.pseudo_sensor_register", "tools.plan_diffusion_map_register"], allow_failed_imports=False)
pseudo_target_loader = dict(type="LoadPseudoSensorBEVTargets", root="data/nuscenes/pseudo_sensor_bev48",
                            bev_range=[-51.2, -51.2, 51.2, 51.2], grid=[48, 48], obj_z_min=-1.4)
pseudo_sensor = dict(
    type="PseudoSensorBEVGenerator", embed_dims=256, num_heads=8, num_layers=2, ffn_ratio=4, dropout=0.0,
    grid=[48, 48], bev_range=[-51.2, -51.2, 51.2, 51.2], pos_dim=256,
    kv_mode="augment", use_camera=False, detach_language=False,
    loss_weights=dict(lidar_occ=0.5, lidar_height=0.1, radar_occ=0.5, radar_vel=0.1),
    pseudo_type_id=7, eval_kv_drop=None,
)
model = dict(
    type="PseudoSensorSparseDetector",
    pseudo_sensor=pseudo_sensor,
    distill=None,
    head=dict(onedecoder_head=dict(qwen_token_attn=dict(type="PseudoSensorTokenAttn"))),
)

train_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5),
    dict(type="ResizeCropFlipImage"),
    dict(type="MultiScaleDepthMapGenerator", downsample=strides[:num_depth_layers]),
    dict(type="BBoxRotation"),
    dict(type="PhotoMetricDistortionMultiViewImage"),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="CircleObjectRangeFilter", class_dist_thred=[55] * len(det_class_names)),
    dict(type="InstanceNameFilter", classes=det_class_names),
    dict(type="VectorizeMap", roi_size=map_roi_size, simplify=False, normalize=False,
         sample_num=map_num_pts, permute=True),
    teacher_loader,
    pseudo_target_loader,  # 학습 정답 전용
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz",
               "gt_agent_fut_trajs", "gt_agent_fut_masks",
               "gt_ego_plan_sft_2hz",  # 기준 sft_target_base.py 와 같은 학습 전용 SFT 정답
               "pseudo_sensor_target"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]
data = dict(train=dict(pipeline=train_pipeline,
                       plan_sft_target_file="results/mcmc_sft/pseudo_sensor_b_e3_nuim_v23/targets_mcmc.npz"))

load_from = "./results/hipad_nusc_pseudo_sensor_b_e3_nuim_stage2/iter_35160_ema.pth"
run_name = "hipad_nusc_pseudo_sensor_b_e3_nuim_stage3_sft_mcmc"
