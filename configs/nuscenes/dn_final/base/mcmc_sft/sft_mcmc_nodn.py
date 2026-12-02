# 수정(2026-11-27): 사용자 승인 "nuScenes DN 최종 학습" — 새 파일. 설계 docs/nusc_dn_final_20261127.md §5(교사 없는 기준 절제).
#   교사 없는 기준(nodn) MCMC SFT = LaQ-AD 최종 MCMC SFT(../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py)에서 언어 교사만 뺀 것.
#   정답 파일 = 교사 없는 기준(nodn) 2단계 EMA 로 같은 v2.3 절차로 만든 것. 시드는 --seed.
_base_ = ["../../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py"]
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
model = dict(qwen_cache_dir=None, head=dict(onedecoder_head=dict(qwen_token_attn=None)))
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
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz",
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
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "gt_bboxes_3d", "gt_labels_3d", "timestamp", "projection_mat",
               "image_wh", "ego_status", "gt_ego_fut_cmd"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "scene_token", "token"],
    ),
]
data = dict(train=dict(pipeline=train_pipeline, plan_sft_target_file="results/mcmc_sft/dnfinal_base_nodn_v23/targets_mcmc.npz"),
            val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))
load_from = "./results/hipad_nusc_dnfinal_base_nodn_stage2_final_ema.pth"
run_name = "hipad_nusc_dnfinal_base_nodn_stage3_sft_mcmc"
