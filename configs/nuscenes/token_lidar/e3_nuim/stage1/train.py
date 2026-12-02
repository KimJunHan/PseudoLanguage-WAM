# 수정(2026-11-17): 사용자 결정 "option B" — LiDAR 토큰 비교를 nuScenes 최종 레시피(E3 + nuImages + EMA)로 처음부터 다시 학습.
#   기준 = LaQ-AD 최종 1단계 ../../../v2_teacher/stage1/train_e3_nuim_ddp4.py(과제별 FFN·norm, nuImages R50, EMA 0.9998/2,000 step).
#   그 config 를 상속하고 아래 두 묶음만 바꾼다.
#   [A] GPU 4장 DDP → GPU 1장 × 기울기 누적 4 (사용자 승인 11-17 18:1x; GPU2·3 사용 불가).
#       최종 1단계 머리 주석의 등가 규칙을 거꾸로 적용: 4 GPU × batch 16 × 누적 1(스트림 그룹 1) = 1 GPU × batch 16 × 누적 4(스트림 그룹 4).
#       optimizer step 당 독립 시퀀스 64·표본 64·lr 4e-4·step 수 43,900·warmup 500 step·cosine·clip 25 는 같다.
#       iter 기준 값은 누적 수(4)를 곱한다: 에폭당 439 → 1,756, 총 43,900 → 175,600, warmup 500 → 2,000, 체크포인트 매 에폭(1,756).
#       EMA 는 같은 decay 0.9998·ramp 2,000 을 optimizer step 마다(update_every = 4) 갱신 → 갱신 횟수 43,900 으로 같다.
#       DDP 와 남는 차이(수식상 등가가 아닌 것):
#         (i) 손실 정규화 num_pos 의 reduce_mean — DDP 는 rank 4개 평균, 1 GPU 는 micro-batch 마다 자기 값(누적 4 개 각각 /4).
#         (ii) BN 이동 통계 — DDP 는 rank0 의 batch 16 통계, 1 GPU 는 micro-batch 4개가 차례로 갱신(같은 batch 16 크기).
#         (iii) 증강 난수 — DDP 는 rank 별 seed+rank(seed_rank_offset), 1 GPU 는 한 프로세스 난수열(분포 같음).
#         샘플러 슬롯 배정은 같다(group_in_batch_sampler: 그룹 k 슬롯 = 가상 GPU rank k). 1 GPU×누적4 는 LaQ-AD 의 원래 1 GPU 레시피
#         (../../../v2_teacher/stage1/train.py, 175,600 iter)와 같은 형태다.
#       backbone_cp_non_reentrant·seed_rank_offset 은 상속 그대로(1 GPU: 수식 동일, rank 0 → seed 오프셋 0).
#   [B] 센서 토큰 가지(../../stage1/train.py 와 같은 값 — 언어 교사 캐시 2,369 토큰 × 1536 → LiDAR BEV 2,304 토큰 × 256):
#       model.type SensorTokenSparseDetector + sensor_token_encoder, qwen_token_attn.qwen_hidden_dim 256·유형 1 종("lidar")·route_segs None,
#       파이프라인 교사 캐시 읽기 자리 → LiDAR sweep 읽기·범위 필터·텐서화, Collect qwen_* → lidar_points,
#       데이터셋 NuScenes3DFusionDataset + nuscenes_fusion_infos_{train,val}.pkl(표본·순서·GT 동일), custom_imports.
#   그 밖의 값(lr·wd·배수·손실·fp16 정적 배율 32·neck bf16·704×256·100 에폭·평가 설정)은 최종 1단계와 같다.
#   확인: Config.fromfile 펼친 결과를 최종 config 와 비교(docs/token_sensor_e3_nuim_20261117/ 의 diff).
_base_ = ["../../../v2_teacher/stage1/train_e3_nuim_ddp4.py"]

# ---- [A] 1 GPU × 누적 4 ----
batch_size = 16
cumulative_iters = 4
num_gpus = 1
num_epochs = 100
num_stream_groups = cumulative_iters
num_iters_per_epoch = int(28130 // (batch_size * cumulative_iters)) * cumulative_iters   # 1,756
runner = dict(type="IterBasedRunner", max_iters=num_iters_per_epoch * num_epochs)        # 175,600
checkpoint_config = dict(interval=num_iters_per_epoch, max_keep_ckpts=3)
evaluation = dict(interval=num_iters_per_epoch)
optimizer_config = dict(type="GradientCumulativeOptimizerHook", cumulative_iters=cumulative_iters,
                        grad_clip=dict(max_norm=25, norm_type=2))
lr_config = dict(policy="CosineAnnealing", warmup="linear", warmup_iters=500 * cumulative_iters, warmup_ratio=1.0 / 3,
                 min_lr_ratio=1e-3)
custom_hooks = [dict(type="EMASidecarHook", decay=0.9998, ramp_steps=2000, update_every=cumulative_iters, max_keep=3,
                     priority="ABOVE_NORMAL")]

# ---- 최종 config 와 같은 값(상속 config 는 base 변수를 참조할 수 없어 다시 적는다; 값 불변) ----
det_class_names = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# ---- [B] 센서 토큰 가지 ----
custom_imports = dict(imports=["tools.sensor_tokens_register"], allow_failed_imports=False)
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
            num_stream_groups=num_stream_groups,   # [A]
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
    *points_pipeline,  # [B] 교사 캐시 읽기 자리 → LiDAR 점
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", sensor_points_key, "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz"],
         # [A] 스트림 그룹 4 → 샘플러가 붙이는 "stream_group" 을 다시 넣는다(최종 DDP config 는 그룹 1 이라 뺐다)
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]

test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5),  # [B] 키프레임 LiDAR(토큰 입력)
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
    samples_per_gpu=batch_size,
    num_stream_groups=num_stream_groups,   # [A]
    train=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_train.pkl", pipeline=train_pipeline),
    val=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_val.pkl", pipeline=test_pipeline),
    test=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_val.pkl", pipeline=test_pipeline),
)

run_name = "hipad_nusc_token_lidar_e3_nuim_stage1"
