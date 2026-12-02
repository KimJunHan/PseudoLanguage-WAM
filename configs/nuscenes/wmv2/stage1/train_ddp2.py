# 수정(2026-11-26): 사용자 결정 "통합 세계 모델 교사 캐시 → 학생 재학습" — 새 파일. ./train_ddp4.py(= 기준 1단계 + wmv2 교사)의
#   GPU 2장 판. optimizer step 당 표본·lr·BN 통계 묶음을 기준과 똑같이 맞춘다:
#     기준  GPU 4 × batch 16 × 누적 1 (스트림 그룹 1) = step 당 독립 시퀀스 64, lr 4e-4, step 43,900
#     이 판 GPU 2 × batch 16 × 누적 2 (스트림 그룹 2) = 16 × 2 × 2 = 64, lr 4e-4, step 43,900
#   GPU 당 batch 16 을 유지한다 — 백본·neck BN 이 학습 BN(norm_eval=False)이라 GPU 당 batch 가 BN 통계 묶음 크기다.
#   샘플러 슬롯 배정도 같다(models/loader/samplers/group_in_batch_sampler.py: 그룹 k 슬롯 = 가상 GPU rank (rank×G + k)).
#   iter 는 micro-step 이므로 iter 기준 값만 ×2: 에폭당 439 → 878, 총 43,900 → 87800, warmup 500 → 1000, 체크포인트·평가 간격 878.
#   EMA 는 optimizer step 마다(update_every=2), decay 0.9998·ramp 2,000 step 그대로.
_base_ = ["./train_ddp4.py"]
batch_size = 16
cumulative_iters = 2
num_gpus = 2
num_epochs = 100
num_iters_per_epoch = int(28130 // (batch_size * 4)) * cumulative_iters   # 878
runner = dict(type="IterBasedRunner", max_iters=num_iters_per_epoch * num_epochs)   # 87800
checkpoint_config = dict(interval=num_iters_per_epoch, max_keep_ckpts=3)
evaluation = dict(interval=num_iters_per_epoch)
optimizer_config = dict(type="GradientCumulativeOptimizerHook", cumulative_iters=cumulative_iters,
                        grad_clip=dict(max_norm=25, norm_type=2))
lr_config = dict(policy="CosineAnnealing", warmup="linear", warmup_iters=500 * cumulative_iters, warmup_ratio=1.0 / 3, min_lr_ratio=1e-3)
custom_hooks = [dict(type="EMASidecarHook", decay=0.9998, ramp_steps=2000, update_every=cumulative_iters, max_keep=3,
                     priority="ABOVE_NORMAL")]

# ---- ./train_ddp4.py 와 같은 값·교사 로더(다시 적음). 학습 파이프라인만 meta_keys 에 stream_group 추가(스트림 그룹 2 개) ----
det_class_names = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

teacher_cache_root = "data/nuscenes/laq_cache_wm"
teacher_folders = ["context", "detection", "tracking", "motion", "map", "plan", "action", "wm_objects"]  # 유형 번호 0..7
teacher_expect_lens = None   # None = 폴더 _meta.json "L" → 전 표본 같은 길이 검사
teacher_meta_expect = {f: dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
                       for f in teacher_folders[:7]}   # 기존 7 폴더 = 기준과 같은 검사
teacher_meta_expect["wm_objects"] = dict(hidden_dim=1536, layer=18, pool="line_mean_l18", teacher_chain_verified=True)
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

run_name = "hipad_nusc_laq_wmv2_stage1_e3_nuim_ddp2"
