# 수정(2026-12-03): 자차 속도 지름길 수정(EP) — ../mcmc_sft/sft_mcmc.py 와 같고 학습 파이프라인의 교사 캐시 적재기만
#   LoadTeacherCacheNuscEP(EP 표본 = EP 캐시, 나머지 = 원 캐시)로 바꾼다. 평가(test) 파이프라인·정답·lr·iter 는 그대로.
#   사전 등록 docs/ego_shortcut_fix_prereg_20261203.md. 파이프라인 목록은 상속 병합이 안 돼 sft_target_base.py 와 같은 목록을 다시 적는다.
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
ep_cache_root = "data/nuscenes/laq_cache_ep"   # 수정(2026-12-03): EP 캐시(tools/ego_shortcut/extract_teacher_cache_ep.py)
teacher_loader = dict(type="LoadTeacherCacheNuscEP", cache_root=teacher_cache_root, ep_root=ep_cache_root,  # 수정(2026-12-03)
                      folders=teacher_folders, hidden_dim=1536, expect_lens=None, meta_expect=teacher_meta_expect)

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
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz",
               "gt_agent_fut_trajs", "gt_agent_fut_masks",
               "gt_ego_plan_sft_2hz"],  # 수정(2026-11-05): 사용자 지시 "MCMC SFT 확인한대로 진행" — 학습 전용 SFT 정답
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]

data = dict(train=dict(pipeline=train_pipeline))
run_name = "hipad_nusc_laq_v2_teacher_stage3_sft_mcmc_ep"
# 수정(2026-12-03): 사전 등록 §2 — SFT 는 EP 2단계(./../train_e3_nuim_ep.py)의 EMA 에서 시작한다(기준 SFT 가 기준 2단계 EMA 에서 시작한 것과 같은 규칙).
#   이 파일은 2단계 EP 학습이 끝나 EMA 변환(tools/ema_to_ckpt.py)까지 된 뒤에만 쓴다. 스모크는 --cfg-options load_from=<기준 2단계 EMA>.
load_from = "./results/hipad_nusc_laq_v2_teacher_stage2_e3_nuim_ep/iter_35160_ema.pth"
