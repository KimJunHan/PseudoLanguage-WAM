# 수정(2026-11-17): 사용자 결정 "option B" — 레이더 토큰 MCMC SFT, E3 + nuImages 최종 레시피.
#   ../../../token_lidar/e3_nuim/mcmc_sft/sft_mcmc.py(LiDAR 토큰판)과 레시피·코드가 같고 센서 가지만 다르다 — 옛 ../../stage2/train.py(레이더 E0 판)와
#   같은 레이더 값: 레이더 5 대 × 6 sweep 누적, 점 7 열(x,y,z,rcs,vx_comp,vy_comp,time_lag), RadarPillarBEVEncoder(기둥 1.067 m, 96² → 48²×256),
#   유형 임베딩 1 종("radar"). LiDAR sweep 은 읽지 않고, 키프레임 LiDAR 1 장은 학습 때 깊이 보조 감독 GT 용으로만 읽는다(언어 런과 같음).
#   평가 파이프라인은 키프레임 LiDAR 를 읽지 않는다.
_base_ = ["../../../token_lidar/e3_nuim/mcmc_sft/sft_mcmc.py"]

# ---- base 와 같은 값(재기재; 값 불변) ----
det_class_names = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
token_pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
token_grid = (48, 48)

# ---- 레이더 토큰 ----
lidar_sweeps = None
radar_sweeps = 6
sensor_points_key = "radar_points"
sensor_token_encoder = dict(
    _delete_=True,
    type="SensorBEVTokenizer", token_grid=token_grid, pos_dim=256,
    bev_encoder=dict(
        type="RadarPillarBEVEncoder", in_channels=7, points_key=sensor_points_key,
        voxel_size=[102.4 / 96, 102.4 / 96], pc_range=token_pc_range, pfn_channels=64,
        stage_channels=[64, 128], stage_layers=[2, 2], stage_strides=[1, 2],
        out_indices=[1], out_channels=256),
)
points_pipeline = [
    dict(type="LoadRadarPointsMultiSweeps", sweeps_num=radar_sweeps, out_key=sensor_points_key),
    dict(type="PointsRangeFilterFusion", point_cloud_range=token_pc_range, keys=[sensor_points_key]),
    dict(type="FusionPointsToTensor", keys=[sensor_points_key]),
]

model = dict(
    sensor_token_encoder=sensor_token_encoder,
    head=dict(onedecoder_head=dict(qwen_token_attn=dict(token_type_names=["radar"]))),
)

train_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5),  # 깊이 보조 GT 용(언어 런과 같음)
    dict(type="ResizeCropFlipImage"),
    dict(type="MultiScaleDepthMapGenerator", downsample=strides[:num_depth_layers]),
    dict(type="BBoxRotation"),
    dict(type="PhotoMetricDistortionMultiViewImage"),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="CircleObjectRangeFilter", class_dist_thred=[55] * len(det_class_names)),
    dict(type="InstanceNameFilter", classes=det_class_names),
    dict(type="VectorizeMap", roi_size=map_roi_size, simplify=False, normalize=False,
         sample_num=map_num_pts, permute=True),
    *points_pipeline,  # 교사 캐시 읽기 자리 → 레이더 점
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", sensor_points_key, "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               ] + ["gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz",
               "gt_agent_fut_trajs", "gt_agent_fut_masks",
               "gt_ego_plan_sft_2hz"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]

test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="ResizeCropFlipImage"),
    dict(type="BEVObjectRangeFilter", point_cloud_range=point_cloud_range),
    dict(type="InstanceNameFilter", classes=det_class_names),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    *points_pipeline,  # 교사 캐시 읽기 자리 → 레이더 점
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", sensor_points_key, "gt_bboxes_3d", "gt_labels_3d", "timestamp", "projection_mat",
               "image_wh", "ego_status", "gt_ego_fut_cmd"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "scene_token", "token"],
    ),
]

data = dict(train=dict(pipeline=train_pipeline, plan_sft_target_file="results/mcmc_sft/token_radar_e3_nuim_v23/targets_mcmc.npz"), val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))

load_from = "./results/hipad_nusc_token_radar_e3_nuim_stage2/iter_35160_ema.pth"  # 같은 센서 2단계 EMA

run_name = "hipad_nusc_token_radar_e3_nuim_stage3_sft_mcmc"
