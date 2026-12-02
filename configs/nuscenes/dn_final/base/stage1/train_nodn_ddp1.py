# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습" — 새 파일. 설계 docs/nusc_dn_final_20261127.md §5(교사 없는 기준 절제).
#   ./train_nodn_ddp4.py 의 GPU 1 장 판(GPU 1 × batch 16 × 누적 4, 스트림 그룹 4) — ../../lang/stage1/train_ddp1.py 와 같은 등가 규칙.
_base_ = ["./train_nodn_ddp4.py"]
batch_size = 16
cumulative_iters = 4
num_gpus = 1
num_epochs = 100
num_iters_per_epoch = int(28130 // (batch_size * 4)) * cumulative_iters   # 1756
runner = dict(type="IterBasedRunner", max_iters=num_iters_per_epoch * num_epochs)   # 175600
checkpoint_config = dict(interval=num_iters_per_epoch, max_keep_ckpts=3)
evaluation = dict(interval=num_iters_per_epoch)
optimizer_config = dict(type="GradientCumulativeOptimizerHook", cumulative_iters=cumulative_iters,
                        grad_clip=dict(max_norm=25, norm_type=2))
lr_config = dict(policy="CosineAnnealing", warmup="linear", warmup_iters=500 * cumulative_iters, warmup_ratio=1.0 / 3, min_lr_ratio=1e-3)
custom_hooks = [dict(type="EMASidecarHook", decay=0.9998, ramp_steps=2000, update_every=cumulative_iters, max_keep=3,
                     priority="ABOVE_NORMAL")]
det_class_names = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
# ---- 교사 없음: 교사 캐시 읽기·qwen_* 키·언어 교차 어텐션 모듈을 뺀다(qwen_attn 연산 자리는 모듈 None → 아무것도 하지 않음) ----
teacher_cache_root = None
teacher_folders = None
teacher_expect_lens = None
teacher_meta_expect = None
teacher_loader = None
qwen_cache_dir = None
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
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]
data = dict(samples_per_gpu=batch_size, num_stream_groups=cumulative_iters, train=dict(pipeline=train_pipeline))
model = dict(head=dict(onedecoder_head=dict(num_stream_groups=cumulative_iters)))
run_name = "hipad_nusc_dnfinal_base_nodn_stage1_ddp1"
