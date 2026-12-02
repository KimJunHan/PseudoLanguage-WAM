# 수정(2026-11-26): 사용자 결정 "통합 세계 모델 교사 캐시 → 학생 재학습" — 새 파일(사본).
#   기준 = LaQ-AD 최종 MCMC SFT configs/nuscenes/v2_teacher/stage2/mcmc_sft/sft_mcmc.py(1 GPU × 8 × 누적 6, 7,032 iter, lr 2e-6 고정, EMA;
#   정답 v2.3 = gen_mcmc_targets.py eps 0.5·10 단계·seed 20261105·smooth ℓ 1 s·속도 구간 0.5/3/6/9·후진 금지 0.05 m). 시드는 --seed 로.
#   기준과 다른 점: 교사 캐시 위치 laq_cache_wm · 폴더 += wm_objects(유형 7) · 유형 임베딩 7→8 · 실행 이름/시작 가중치 경로(태그 wmv2).
#   나머지는 기준을 상속(tools/verify_v2/check_wmv2_configs.py 가 병합 config 전체를 기준과 비교).
#   정답 파일 = wmv2 2단계 EMA 로 같은 절차로 새로 만든 것(results/mcmc_sft/wmv2_e3_nuim_v23/targets_mcmc.npz).
#   GPU 1장 그대로 — 시드 3개를 GPU 3장에 나란히 돌린다(기준 배치와 비트 같은 구성).
_base_ = ["../../v2_teacher/stage2/mcmc_sft/sft_mcmc.py"]

det_class_names = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
point_cloud_range = [-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

# ---- 교사 캐시(바뀐 부분) ----
teacher_cache_root = "data/nuscenes/laq_cache_wm"
teacher_folders = ["context", "detection", "tracking", "motion", "map", "plan", "action", "wm_objects"]  # 유형 번호 0..7
teacher_expect_lens = None   # None = 폴더 _meta.json "L" → 전 표본 같은 길이 검사
teacher_meta_expect = {f: dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
                       for f in teacher_folders[:7]}   # 기존 7 폴더 = 기준과 같은 검사
teacher_meta_expect["wm_objects"] = dict(hidden_dim=1536, layer=18, pool="line_mean_l18", teacher_chain_verified=True)
qwen_cache_dir = teacher_cache_root

teacher_loader = dict(type="LoadTeacherCacheNusc", cache_root=teacher_cache_root, folders=teacher_folders,
                      hidden_dim=1536, expect_lens=teacher_expect_lens, meta_expect=teacher_meta_expect)

model = dict(
    qwen_cache_dir=qwen_cache_dir,
    head=dict(onedecoder_head=dict(qwen_token_attn=dict(num_token_types=8, token_type_names=teacher_folders, route_segs=None))),
)

# ---- 파이프라인(기준 configs/nuscenes/v2_teacher/stage2/train.py 와 같은 목록, 교사 로더만 바뀜) ----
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
    teacher_loader,
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "gt_bboxes_3d", "gt_labels_3d", "timestamp", "projection_mat",
               "image_wh", "ego_status", "gt_ego_fut_cmd"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "scene_token", "token"],
    ),
]

data = dict(train=dict(pipeline=train_pipeline, plan_sft_target_file="results/mcmc_sft/wmv2_e3_nuim_v23/targets_mcmc.npz"),
            val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))

load_from = "./results/hipad_nusc_laq_wmv2_stage2_final_ema.pth"

run_name = "hipad_nusc_laq_wmv2_stage3_sft_mcmc"
