# 수정(2026-11-09): VRAM→속도(docs/vram_speed_nocp_20261109.md, 사용자 결정 "GPU 당 배치 키우고 누적 줄이기 승인") — NAVSIM 1단계
#   z 속도 수정 레시피(./train_e3_nuim_ddp2_gtfilt_vz0.py: z(-5,10)·카메라 시야 GT 필터 + VZ 0 고정·vel_dims=2, lr 4e-4)의 GPU 당 배치 32 변형.
#   (1) 체크포인팅 끔 + BN momentum 호환(./train_e3_nuim_ddp2_gtfilt_nocp.py 와 같은 이유).
#   (2) GPU 2장 × 배치 32 × 누적 1(GPU 당 스트림 그룹 1): optimizer step 당 표본·독립 시퀀스 64, lr 4e-4 그대로.
#       샘플러 슬롯 = 전역 rank × 32 + j(0..63). [레시피 변화 — 사용자 승인] BN 배치 통계 표본 16 → 32(한 forward 의 BN 배치).
#   (3) iter 기준 값 = optimizer step × 1: 에폭 3,226 → 1,613 iter, 총 87,102 → 43,551(step 43,551 불변), warmup 1,000 → 500(= step 500),
#       체크포인트·평가 매 에폭(1,613), EMA update_every 2 → 1(decay 0.999798·ramp 1,984 는 step 기준 불변). LR cosine 은 iter/max_iters → 같은 step 곡선.
#   (4) 그룹 1 이면 샘플러가 stream_group 키를 붙이지 않으므로 Collect meta_keys 에서 뺀다(nuScenes train_e3_ddp4.py 와 같은 규칙).
#       train_pipeline 은 ./train_e3_nuim_ddp2_gtfilt.py 의 것을 그대로 다시 적은 것(리스트는 상속 병합 불가) — meta_keys 의 stream_group 만 다름.
#   측정(GPU0, 1 GPU, 다른 학습과 공유): GPU 당 최대 할당 41.7 GB(nvidia-smi 46 GB, H200 의 32 %). 2단계 load_from 은 짝 config 참고.
_base_ = ["./train_e3_nuim_ddp2_gtfilt_vz0.py"]

num_gpus, batch_size, cumulative_iters, num_epochs = 2, 32, 1, 27
num_stream_groups = cumulative_iters
navsim_train_scenes = 103288
num_iters_per_epoch = int(navsim_train_scenes // (num_gpus * batch_size * cumulative_iters)) * cumulative_iters   # 1,613

# ---- ./train_e3_nuim_ddp2_gtfilt.py 와 같은 값(base 변수 직접 참조 불가 → 다시 적음; 값 불변) ----
det_class_names = ["vehicle", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
map_roi_size = (60, 30)
teacher_folders = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
teacher_loader = dict(type="LoadTeacherCacheNusc", cache_root="data/navsim/laq_cache", folders=teacher_folders,
                      hidden_dim=1536, expect_lens=None,
                      meta_expect={f: dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
                                   for f in teacher_folders})
train_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="LoadPointsFromPcdNavsim", coord_type="LIDAR", load_dim=5, use_dim=5),
    dict(type="ResizeCropFlipImage"),
    dict(type="MultiScaleDepthMapGenerator", downsample=strides[:num_depth_layers]),
    dict(type="BBoxRotation"),
    dict(type="PhotoMetricDistortionMultiViewImage"),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    dict(type="CircleObjectRangeFilter", class_dist_thred=[55] * len(det_class_names)),
    dict(type="ObjectHeightRangeFilter", z_range=(-5.0, 10.0)),
    dict(type="CameraFOVObjectFilter", margin_frac=0.05, min_depth=0.1, crop_top=0.0,
         expect_cameras=("CAM_L0", "CAM_F0", "CAM_R0")),
    dict(type="InstanceNameFilter", classes=det_class_names),
    dict(type="VectorizeMap", roi_size=map_roi_size, simplify=False, normalize=False, sample_num=map_num_pts, permute=True),
    teacher_loader,
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token"]),   # (4) stream_group 뺌
]

data = dict(samples_per_gpu=batch_size, num_stream_groups=num_stream_groups, train=dict(pipeline=train_pipeline))
optimizer_config = dict(cumulative_iters=cumulative_iters)
lr_config = dict(warmup_iters=500 * cumulative_iters)                    # 500 iter = step 500
runner = dict(max_iters=num_iters_per_epoch * num_epochs)                # 43,551 = step 43,551
checkpoint_config = dict(interval=num_iters_per_epoch)
evaluation = dict(interval=num_iters_per_epoch,
                  jsonfile_prefix="evaluation/hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0_b32")
custom_hooks = [dict(type="EMASidecarHook", decay=0.999798, ramp_steps=1984, update_every=cumulative_iters,
                     max_keep=3, priority="ABOVE_NORMAL"),
                dict(type="BackboneBNMomentumCompatHook", base_momentum=0.1, prefix="layer", priority="VERY_HIGH")]
model = dict(img_backbone=dict(with_cp=False), head=dict(onedecoder_head=dict(num_stream_groups=num_stream_groups)))
run_name = "hipad_navsim_laq_v2_teacher_stage1_e3_nuim_ddp2_gtfilt_vz0_b32"
