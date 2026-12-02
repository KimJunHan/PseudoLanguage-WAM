# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 선택(기본 끔): 특징 증류판(변형 B + 증류).
#   ./train.py 에 더해 생성 BEV 토큰이 LiDAR·레이더 토큰 모델(configs/nuscenes/token_{lidar,radar}/e3_nuim, 11-17 시작)의 1단계 EMA 인코더가
#   실제 점으로 만든 BEV 토큰(같은 48×48·행 우선)을 따라가게 한다(선형 어댑터 뒤 1 − cos, 가중치 0.5). 교사 인코더는 동결·state_dict 밖.
#   필요: 두 토큰 모델의 1단계 EMA 체크포인트(아래 경로)와, 학습 파이프라인의 LiDAR 10 sweep·레이더 5×6 sweep 점 읽기(표본당 NFS 41 파일 —
#   자료 대기가 늘 수 있다). 체크포인트가 없으면 빌드에서 즉시 실패한다. 평가 파이프라인은 ./train.py 와 같다(점 읽지 않음).
_base_ = ["./train.py"]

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
pseudo_target_loader = dict(type="LoadPseudoSensorBEVTargets", root="data/nuscenes/pseudo_sensor_bev48",
                            bev_range=[-51.2, -51.2, 51.2, 51.2], grid=[48, 48], obj_z_min=-1.4)
token_pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]

# token_{lidar,radar}/e3_nuim/stage1/train.py 의 sensor_token_encoder 와 같은 값
lidar_tokenizer = dict(
    type="SensorBEVTokenizer", token_grid=(48, 48), pos_dim=256,
    bev_encoder=dict(type="PillarBEVEncoder", in_channels=5, points_key="lidar_points",
                     voxel_size=[102.4 / 384, 102.4 / 384], pc_range=token_pc_range, pfn_channels=64,
                     stage_channels=[64, 128, 256], stage_layers=[3, 5, 5], stage_strides=[2, 2, 2],
                     out_indices=[2], out_channels=256))
radar_tokenizer = dict(
    type="SensorBEVTokenizer", token_grid=(48, 48), pos_dim=256,
    bev_encoder=dict(type="RadarPillarBEVEncoder", in_channels=7, points_key="radar_points",
                     voxel_size=[102.4 / 96, 102.4 / 96], pc_range=token_pc_range, pfn_channels=64,
                     stage_channels=[64, 128], stage_layers=[2, 2], stage_strides=[1, 2],
                     out_indices=[1], out_channels=256))
model = dict(
    distill=dict(
        _delete_=True,   # base 의 distill=None 을 대체
        lidar=dict(tokenizer=lidar_tokenizer,
                   checkpoint="results/hipad_nusc_token_lidar_e3_nuim_stage1/iter_175600_ema.pth"),
        radar=dict(tokenizer=radar_tokenizer,
                   checkpoint="results/hipad_nusc_token_radar_e3_nuim_stage1/iter_175600_ema.pth"),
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
    teacher_loader,
    pseudo_target_loader,
    # 증류 교사 입력(학습 전용): 토큰 모델과 같은 점 읽기
    dict(type="LoadPointsFromMultiSweepsFusion", sweeps_num=10, in_key="points", out_key="lidar_points"),
    dict(type="LoadRadarPointsMultiSweeps", sweeps_num=6, out_key="radar_points"),
    dict(type="PointsRangeFilterFusion", point_cloud_range=token_pc_range, keys=["lidar_points", "radar_points"]),
    dict(type="FusionPointsToTensor", keys=["lidar_points", "radar_points"]),
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz",
               "pseudo_sensor_target", "lidar_points", "radar_points"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]
anno_root = "data/infos/"
data = dict(train=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_train.pkl",
                       pipeline=train_pipeline))
run_name = "hipad_nusc_pseudo_sensor_b_distill_e3_nuim_stage1"
