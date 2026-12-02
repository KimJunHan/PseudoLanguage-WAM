# 수정(2026-11-17): 사용자 결정 "option B" — LiDAR 토큰 MCMC SFT(3단계), LaQ-AD 최종 nuScenes 행과 같은 레시피.
#   기준 = ../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py(→ sft_target_base.py → sft_base.py → ../train_e3_nuim.py):
#     lr 2e-6 고정, 2 에폭 7,032 micro-iter(누적 6), EMA 0.99251/53 update_every 6, 계획 정답 = MCMC v2.3 정답 파일의 SFT 키,
#     plan_sft_key="gt_ego_plan_sft_2hz", 시드는 실행 인자(--seed 0/1/2).
#   그 config 를 상속하고 바꾸는 것:
#   (1) 센서 토큰 가지 — ../stage2/train.py 와 같은 값(모델·파이프라인·데이터셋·custom_imports).
#       train Collect 키에 "gt_ego_plan_sft_2hz" 를 넣는 것은 기준 sft_target_base.py 와 같다.
#   (2) load_from = 같은 센서 2단계 EMA(results/hipad_nusc_token_lidar_e3_nuim_stage2/iter_35160_ema.pth).
#   (3) 정답 파일 = 같은 센서 2단계 EMA 의 train 덤프로 같은 생성기(tools/mcmc_sft/gen_mcmc_targets.py, v2.3 설정)를 돌린 것
#       results/mcmc_sft/token_lidar_e3_nuim_v23/targets_mcmc.npz (LaQ-AD 는 results/mcmc_sft/nuim_e3_ema_v23/).
_base_ = ["../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py"]

# ---- 기준 config 와 같은 값(재기재; 값 불변) ----
det_class_names = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# ---- (1) 센서 토큰 가지 ----
custom_imports = dict(imports=["tools.sensor_tokens_register", "tools.plan_diffusion_map_register"], allow_failed_imports=False)
teacher_cache_root = None
teacher_folders = None
teacher_expect_lens = None
teacher_meta_expect = None
teacher_loader = None
qwen_cache_dir = None

token_pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
token_grid = (48, 48)
lidar_sweeps = 10
sensor_points_key = "lidar_points"
sensor_token_encoder = dict(
    type="SensorBEVTokenizer", token_grid=token_grid, pos_dim=256,
    bev_encoder=dict(
        type="PillarBEVEncoder", in_channels=5, points_key=sensor_points_key,
        voxel_size=[102.4 / 384, 102.4 / 384], pc_range=token_pc_range, pfn_channels=64,
        stage_channels=[64, 128, 256], stage_layers=[3, 5, 5], stage_strides=[2, 2, 2],
        out_indices=[2], out_channels=256),
)
points_pipeline = [
    dict(type="LoadPointsFromMultiSweepsFusion", sweeps_num=lidar_sweeps, in_key="points", out_key=sensor_points_key),
    dict(type="PointsRangeFilterFusion", point_cloud_range=token_pc_range, keys=[sensor_points_key]),
    dict(type="FusionPointsToTensor", keys=[sensor_points_key]),
]

model = dict(
    type="SensorTokenSparseDetector",
    qwen_cache_dir=None,
    sensor_token_encoder=sensor_token_encoder,
    head=dict(
        onedecoder_head=dict(
            qwen_token_attn=dict(
                qwen_hidden_dim=256,
                num_token_types=1,
                token_type_names=["lidar"],
                route_segs=None,
            ),
        ),
    ),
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
    *points_pipeline,  # 교사 캐시 읽기 자리 → LiDAR 점
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", sensor_points_key, "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz",
               "gt_agent_fut_trajs", "gt_agent_fut_masks",
               "gt_ego_plan_sft_2hz"],  # 기준 sft_target_base.py 와 같은 학습 전용 SFT 정답
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]

test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5),
    dict(type="ResizeCropFlipImage"),
    dict(type="BEVObjectRangeFilter", point_cloud_range=point_cloud_range),
    dict(type="InstanceNameFilter", classes=det_class_names),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    *points_pipeline,
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", sensor_points_key, "gt_bboxes_3d", "gt_labels_3d", "timestamp", "projection_mat",
               "image_wh", "ego_status", "gt_ego_fut_cmd"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "scene_token", "token"],
    ),
]

anno_root = "data/infos/"
data = dict(
    # (3) 같은 센서 2단계 EMA 덤프로 만든 v2.3 정답
    train=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_train.pkl", pipeline=train_pipeline,
               plan_sft_target_file="results/mcmc_sft/token_lidar_e3_nuim_v23/targets_mcmc.npz"),
    val=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_val.pkl", pipeline=test_pipeline),
    test=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_val.pkl", pipeline=test_pipeline),
)

load_from = "./results/hipad_nusc_token_lidar_e3_nuim_stage2/iter_35160_ema.pth"   # (2)

run_name = "hipad_nusc_token_lidar_e3_nuim_stage3_sft_mcmc"
