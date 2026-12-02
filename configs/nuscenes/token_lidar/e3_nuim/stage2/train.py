# 수정(2026-11-17): 사용자 결정 "option B" — LiDAR 토큰 2단계, LaQ-AD 최종 2단계 ../../../v2_teacher/stage2/train_e3_nuim.py 와 같은 레시피.
#   그 config(과제별 FFN·norm, '.plan.'/'.ego.' lr ×10, EMA 0.9985/267 update_every 6, 1 GPU 8×6 G=6, 10 에폭 35,160 iter,
#   지도 정렬 선택적 Gaussian 잡음)를 상속하고 바꾸는 것은 둘뿐이다.
#   (1) 센서 토큰 가지 — ../../stage2/train.py 와 같은 값(언어 교사 캐시 → LiDAR BEV 2,304 토큰, SensorTokenSparseDetector,
#       qwen_hidden_dim 256·유형 1 종, 파이프라인·Collect·NuScenes3DFusionDataset, custom_imports 에 센서 모듈 등록 추가).
#   (2) load_from = 같은 센서 1단계 EMA 가중치(../stage1/train.py 의 results/hipad_nusc_token_lidar_e3_nuim_stage1/iter_175600_ema.pth,
#       tools/ema_to_ckpt.py --config ../stage1/train.py 로 만든 것). 최종 2단계도 1단계 EMA(iter_43900_ema)에서 시작한다.
#   센서 인코더·위치 임베딩은 1단계 값을 이어받고 기본 lr(배수 없음) — 언어 런의 사영 MLP 와 같은 취급(옛 token 2단계와 같음).
_base_ = ["../../../v2_teacher/stage2/train_e3_nuim.py"]

# ---- 최종 config 와 같은 값(재기재; 값 불변) ----
det_class_names = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# ---- 센서 토큰 가지 ----
# custom_imports 목록은 상속 시 덮어써지므로 base(지도 정렬 잡음 등록)를 함께 적는다.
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
               "gt_agent_fut_trajs", "gt_agent_fut_masks"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]

test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5),  # 키프레임 LiDAR(토큰 입력)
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
    train=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_train.pkl", pipeline=train_pipeline),
    val=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_val.pkl", pipeline=test_pipeline),
    test=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_val.pkl", pipeline=test_pipeline),
)

load_from = "./results/hipad_nusc_token_lidar_e3_nuim_stage1/iter_175600_ema.pth"

run_name = "hipad_nusc_token_lidar_e3_nuim_stage2"
