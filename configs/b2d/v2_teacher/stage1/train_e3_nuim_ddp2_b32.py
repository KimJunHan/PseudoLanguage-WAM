# 수정(2026-11-09): VRAM→속도(docs/vram_speed_nocp_20261109.md, 사용자 결정 승인) — B2D 1단계 DDP2 레시피 ./train_e3_nuim_ddp2.py
#   (GPU 2장 × 16 × 누적 2, 88,032 micro-iter = step 44,016)의 GPU 당 배치 32 변형.
#   (1) 백본 체크포인팅 끔 + BackboneBNMomentumCompatHook(블록 BN momentum 0.19 = 종전 2 회 갱신과 같은 수식).
#   (2) GPU 2장 × 배치 32 × 누적 1(GPU 당 스트림 그룹 1): step 당 64 표본·lr 그대로. 샘플러 슬롯 = rank × 32 + j(0..63).
#       [레시피 변화 — 사용자 승인] BN 배치 통계 표본 16 → 32.
#   (3) iter 기준 값 = step × 1: 에폭 3,668 iter, 총 44,016(step 불변), warmup 500(= step 500), 체크포인트·평가 매 에폭, EMA update_every 1.
#   (4) 그룹 1 이면 샘플러가 stream_group 키를 붙이지 않으므로 Collect meta_keys 에서 뺀다. train_pipeline 은 ./train.py 의 것을 그대로
#       다시 적은 것(리스트는 상속 병합 불가) — meta_keys 의 stream_group 만 다름.
_base_ = ["./train_e3_nuim_ddp2.py"]

num_gpus, batch_size, cumulative_iters, num_epochs = 2, 32, 1, 12
num_stream_groups = cumulative_iters
b2d_train_frames = 234769
num_iters_per_epoch = int(b2d_train_frames // (num_gpus * batch_size * cumulative_iters)) * cumulative_iters   # 3,668

# ---- ./train.py 와 같은 값(다시 적음; 값 불변) ----
det_class_names = ["car", "van", "truck", "bicycle", "traffic_sign", "traffic_cone", "traffic_light", "pedestrian", "others"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
teacher_cache_root = "data/bench2drive/laq_cache"
teacher_folders = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
teacher_meta_expect = {f: dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
                       for f in teacher_folders}
teacher_loader = dict(type="LoadTeacherCacheB2D", cache_root=teacher_cache_root, folders=teacher_folders,
                      hidden_dim=1536, expect_lens=None, meta_expect=teacher_meta_expect, keyframe_stride=5)
train_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="B2DLoadPointsFromFile"),
    dict(type="ResizeCropFlipImage"),
    dict(type="B2DMultiScaleDepthMapGenerator", downsample=strides[:num_depth_layers]),
    dict(type="BBoxRotation"),
    dict(type="PhotoMetricDistortionMultiViewImage"),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="CircleObjectRangeFilter", class_dist_thred=[55] * len(det_class_names)),
    dict(type="InstanceNameFilter", classes=det_class_names),
    dict(type="VectorizePloyLine", roi_size=map_roi_size, simplify=False, normalize=False,
         sample_num=map_num_pts, permute=True),
    teacher_loader,
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "gt_ego_fut_cmd", "target_point", "ego_status", "ego_status_mask",
               "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_agent_fut_trajs", "gt_agent_fut_masks", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token"]),   # (4) stream_group 뺌
]

data = dict(samples_per_gpu=batch_size, num_stream_groups=num_stream_groups, train=dict(pipeline=train_pipeline))
optimizer_config = dict(cumulative_iters=cumulative_iters)
lr_config = dict(warmup_iters=500 * cumulative_iters)
runner = dict(max_iters=num_iters_per_epoch * num_epochs)                # 44,016 = step 44,016
checkpoint_config = dict(interval=num_iters_per_epoch)
evaluation = dict(interval=num_iters_per_epoch)
custom_hooks = [dict(type="EMASidecarHook", decay=0.999801, ramp_steps=2005, update_every=cumulative_iters,
                     max_keep=3, priority="ABOVE_NORMAL"),
                dict(type="BackboneBNMomentumCompatHook", base_momentum=0.1, prefix="layer", priority="VERY_HIGH")]
model = dict(img_backbone=dict(with_cp=False), head=dict(onedecoder_head=dict(num_stream_groups=num_stream_groups)))
run_name = "hipad_b2d_laq_v2_teacher_stage1_e3_nuim_ddp2_b32"
