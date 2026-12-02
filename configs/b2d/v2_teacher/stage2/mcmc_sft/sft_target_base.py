# 수정(2026-11-12): B2D MCMC SFT 준비(기동 전) — 새 파일. 정답 파일 군(MCMC·randc) 공통: ("temp","2hz") 계획 묶음 정답을 생성 파일의 SFT 키로.
#   ./sft_base.py 와 다른 점(tools/mcmc_sft/check_sft_configs_b2d.py 가 단언):
#   (1) data.train.type = Bench2DriveSFTDataset(tools/b2d_mcmc_sft_register.py — Bench2DriveDataset 하위 클래스, 원 파일 무수정),
#       plan_sft_target_file = 정답 파일(하위 config 에서 지정; None 이면 키가 없어 디코더가 KeyError — 대체 없음).
#   (2) train Collect keys 끝에 "gt_ego_plan_sft_2hz"(나머지 목록·순서는 ../train_e3_nuim.py train_pipeline 그대로 — 리스트는 상속 병합이 안 된다).
#   (3) 디코더 type = SparseOneDecoderB2DSFT(같은 등록 모듈; SparseOneDecoder 하위 클래스, 매개변수 동일) + plan_sft_key_multi →
#       get_gt_trajs 가 ("temp","2hz") 묶음 정답만 이 키로 읽는다. spat 2m·5m, temp 5hz, speed 6 묶음과 모드 배정 기준(spat 2m)은 GT 그대로.
#       평가 출력 plan_temp_2hz = ("temp","2hz") 회귀값이므로 평가 대상 궤적의 정답만 바뀐다(B2D 결정 사항 — docs/b2d_post_s1_prep_20261112.md).
#   (4) custom_imports 에 tools.b2d_mcmc_sft_register 추가(나머지 두 모듈 그대로).
_base_ = ["./sft_base.py"]

custom_imports = dict(imports=["tools.b2d_teacher_register", "tools.plan_diffusion_map_register", "tools.b2d_mcmc_sft_register"],
                      allow_failed_imports=False)
det_class_names = ["car", "van", "truck", "bicycle", "traffic_sign", "traffic_cone", "traffic_light", "pedestrian", "others"]
map_roi_size = (30, 60)
map_num_pts = 20
strides = [4, 8, 16, 32]
num_depth_layers = 3
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
teacher_folders = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
teacher_loader = dict(type="LoadTeacherCacheB2D", cache_root="data/bench2drive/laq_cache", folders=teacher_folders,
                      hidden_dim=1536, expect_lens=None,
                      meta_expect={f: dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
                                   for f in teacher_folders},
                      keyframe_stride=5)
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
               "gt_agent_fut_trajs", "gt_agent_fut_masks",
               "gt_ego_spat_trajs_2m", "gt_ego_spat_masks_2m", "gt_ego_spat_trajs_5m", "gt_ego_spat_masks_5m",
               "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz", "gt_ego_fut_trajs_5hz", "gt_ego_fut_masks_5hz", "ego_input",
               "gt_ego_plan_sft_2hz"],   # 수정(2026-11-12): 학습 전용 SFT 정답
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]
data = dict(train=dict(type="Bench2DriveSFTDataset", pipeline=train_pipeline, plan_sft_target_file=None))
model = dict(head=dict(onedecoder_head=dict(type="SparseOneDecoderB2DSFT", plan_sft_key_multi="gt_ego_plan_sft_2hz")))
