# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습" — 새 파일. ./train_ddp4.py(언어 + DN, GPU 4 × batch 16 × 누적 1)의 GPU 1 × batch 16 × 누적 4(스트림 그룹 4) 판.
#   optimizer step 당 독립 시퀀스·표본 64 · lr 4e-4 · step 43,900 · warmup 500 step · EMA 갱신 43,900 회는 같다
#   (configs/nuscenes/wmv2/stage1/train_ddp1.py 와 같은 등가 규칙; GPU 당 batch 16 유지 = 학습 BN 통계 묶음 크기 유지).
#   iter 기준 값만 ×4: 에폭당 439 → 1756, 총 43,900 → 175600, warmup 500 → 2000, 체크포인트 매 에폭.
_base_ = ["./train_ddp4.py"]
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

# ---- 상속 config 와 같은 값·파이프라인(다시 적음). Collect meta_keys 에 stream_group 만 추가(스트림 그룹 4 개) ----
det_class_names = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
teacher_cache_root = "data/nuscenes/laq_cache"
teacher_folders = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
teacher_expect_lens = None
teacher_meta_expect = {f: dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
                       for f in teacher_folders}
qwen_cache_dir = teacher_cache_root
teacher_loader = dict(type="LoadTeacherCacheNusc", cache_root=teacher_cache_root, folders=teacher_folders,
                      hidden_dim=1536, expect_lens=teacher_expect_lens, meta_expect=teacher_meta_expect)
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
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]
data = dict(samples_per_gpu=batch_size, num_stream_groups=cumulative_iters, train=dict(pipeline=train_pipeline))
model = dict(head=dict(onedecoder_head=dict(num_stream_groups=cumulative_iters)))
run_name = "hipad_nusc_dnfinal_lang_stage1_ddp1"
