# 수정(2026-11-23): 사용자 지시 "nuScenes 인지 향상" — 새 config. MCMC SFT(최종 단계)에도 같은 레이더 교사 예측 증류를 건다.
#   기준 = LaQ-AD 최종 MCMC SFT ../mcmc_sft/sft_mcmc.py(→ sft_target_base → sft_base: lr 2e-6 고정, 7,032 iter, EMA 0.99251/53,
#   인지 고정 안 함, splat 학습 없음). 바꾸는 것:
#   (1) load_from = 증류 2단계 EMA(./train_e3_nuim_rdistill.py 결과), 정답 = 그 2단계 EMA 의 train 덤프로 같은 v2.3 인자로 만든 MCMC 정답.
#   (2) ./train_e3_nuim_rdistill.py 와 같은 교사·증류 가중치·레이더 점 읽기·데이터셋(학습 전용). 평가는 ../test_e3_nuim.py 그대로.
#   MCMC SFT 에서 인지가 다시 0.005 안팎 떨어진 관찰(a) 때문에 같은 교사를 계속 건다(인지 고정은 L2 를 0.08 m 나쁘게 해 쓰지 않음).
_base_ = ["../mcmc_sft/sft_mcmc.py"]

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

custom_imports = dict(imports=["tools.perception_distill_register", "tools.plan_diffusion_map_register"], allow_failed_imports=False)

# ./train_e3_nuim_rdistill.py 와 같은 값
distill_teacher = dict(
    config="configs/nuscenes/token_radar/e3_nuim/stage1/train.py",
    checkpoint="results/hipad_nusc_token_radar_e3_nuim_stage1/iter_175600_ema.pth",
    num_stream_groups=6,
)
distill_loss = dict(det_topk=100, map_topk=50, w_det_cls=0.66, w_det_box=0.45, w_map_cls=0.02, w_map_line=0.36,
                    gamma=2.0, map_closed_thr=[1.0, 0.5, 0.5], layers="all")
model = dict(type="PerceptionDistillSparseDetector", distill_teacher=distill_teacher, distill_loss=distill_loss)

token_pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
radar_points_pipeline = [
    dict(type="LoadRadarPointsMultiSweeps", sweeps_num=6, out_key="radar_points"),
    dict(type="PointsRangeFilterFusion", point_cloud_range=token_pc_range, keys=["radar_points"]),
    dict(type="FusionPointsToTensor", keys=["radar_points"]),
]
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
    *radar_points_pipeline,
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz",
               "gt_agent_fut_trajs", "gt_agent_fut_masks",
               "gt_ego_plan_sft_2hz",
               "radar_points"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]
anno_root = "data/infos/"
data = dict(train=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_train.pkl",
                       pipeline=train_pipeline,
                       plan_sft_target_file="results/mcmc_sft/nuim_e3_rdistill_v23/targets_mcmc.npz"))

load_from = "./results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill/iter_35160_ema.pth"

run_name = "hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_rdistill"
