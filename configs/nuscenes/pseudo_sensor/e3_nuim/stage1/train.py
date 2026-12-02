# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 1단계(변형 B: 생성기는 언어만 읽는다).
#   설계: docs/pseudo_sensor_from_language_20261117.md. 기준 = LaQ-AD 최종 1단계 ../../../v2_teacher/stage1/train_e3_nuim_ddp4.py.
#   그 config 를 상속하고 바꾸는 것은 두 묶음뿐이다.
#   [A] GPU 4장 DDP → GPU 1장 × 기울기 누적 4 — ../../../token_lidar/e3_nuim/stage1/train.py [A] 와 같은 값·같은 근거
#       (optimizer step 당 표본 64·lr 4e-4·step 43,900·warmup 500 step·EMA 0.9998/2,000 갱신 43,900 회. iter 175,600).
#   [B] 가상 센서 가지:
#       model.type PseudoSensorSparseDetector + pseudo_sensor(PseudoSensorBEVGenerator), qwen_token_attn.type PseudoSensorTokenAttn
#       (사영·게이트·state_dict 키는 QwenTokenAttn 과 같다), 학습 파이프라인 끝(교사 캐시 읽기 뒤)에 미리 만든 BEV 정답 읽기 1 단계 +
#       Collect 키 "pseudo_sensor_target", custom_imports.
#       평가(test) 파이프라인·데이터셋(NuScenes3DDataset, nuscenes_infos_{train,val}.pkl)은 LaQ-AD 와 같다 — 추론은 카메라 + 언어만.
#   그 밖의 값(lr·wd·손실·fp16 정적 배율 32·neck bf16·704×256·100 에폭·평가 설정)은 최종 1단계와 같다.
_base_ = ["../../../v2_teacher/stage1/train_e3_nuim_ddp4.py"]

# ---- [A] 1 GPU × 누적 4 (token_lidar/e3_nuim/stage1/train.py 와 같은 값) ----
batch_size = 16
cumulative_iters = 4
num_gpus = 1
num_epochs = 100
num_stream_groups = cumulative_iters
num_iters_per_epoch = int(28130 // (batch_size * cumulative_iters)) * cumulative_iters   # 1,756
runner = dict(type="IterBasedRunner", max_iters=num_iters_per_epoch * num_epochs)        # 175,600
checkpoint_config = dict(interval=num_iters_per_epoch, max_keep_ckpts=3)
evaluation = dict(interval=num_iters_per_epoch)
optimizer_config = dict(type="GradientCumulativeOptimizerHook", cumulative_iters=cumulative_iters,
                        grad_clip=dict(max_norm=25, norm_type=2))
lr_config = dict(policy="CosineAnnealing", warmup="linear", warmup_iters=500 * cumulative_iters, warmup_ratio=1.0 / 3,
                 min_lr_ratio=1e-3)
custom_hooks = [dict(type="EMASidecarHook", decay=0.9998, ramp_steps=2000, update_every=cumulative_iters, max_keep=3,
                     priority="ABOVE_NORMAL")]

# ---- 최종 config 와 같은 값(상속 config 는 base 변수를 참조할 수 없어 다시 적는다; 값 불변) ----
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

# ---- [B] 가상 센서 가지 ----
custom_imports = dict(imports=["tools.pseudo_sensor_register"], allow_failed_imports=False)
pseudo_target_root = "data/nuscenes/pseudo_sensor_bev48"   # tools/pseudo_sensor/build_bev_targets.py 산출(train + val)
pseudo_target_loader = dict(type="LoadPseudoSensorBEVTargets", root=pseudo_target_root,
                            bev_range=[-51.2, -51.2, 51.2, 51.2], grid=[48, 48], obj_z_min=-1.4)
pseudo_sensor = dict(
    type="PseudoSensorBEVGenerator", embed_dims=256, num_heads=8, num_layers=2, ffn_ratio=4, dropout=0.0,
    grid=[48, 48], bev_range=[-51.2, -51.2, 51.2, 51.2], pos_dim=256,
    kv_mode="augment",          # 디코더 K/V = [언어 2,369 ; 가상 센서 2,304]
    use_camera=False,           # 변형 B(주장): 생성기는 언어 토큰만 읽는다
    detach_language=False,
    loss_weights=dict(lidar_occ=0.5, lidar_height=0.1, radar_occ=0.5, radar_vel=0.1),
    pseudo_type_id=7,
    eval_kv_drop=None,
)
model = dict(
    type="PseudoSensorSparseDetector",
    pseudo_sensor=pseudo_sensor,
    distill=None,               # 선택(기본 끔) — ./train_distill.py
    head=dict(
        onedecoder_head=dict(
            num_stream_groups=num_stream_groups,   # [A]
            qwen_token_attn=dict(type="PseudoSensorTokenAttn"),
        ),
    ),
)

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
    pseudo_target_loader,  # [B] 학습 정답 전용(실제 LiDAR/레이더로 미리 만든 BEV)
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "timestamp", "projection_mat", "image_wh", "gt_depth", "focal",
               "ego_status", "ego_status_mask", "gt_bboxes_3d", "gt_labels_3d", "gt_map_labels", "gt_map_pts",
               "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz",
               "pseudo_sensor_target"],  # [B]
         # [A] 스트림 그룹 4 → 샘플러가 붙이는 "stream_group" 을 다시 넣는다(최종 DDP config 는 그룹 1 이라 뺐다)
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]

data = dict(
    samples_per_gpu=batch_size,
    num_stream_groups=num_stream_groups,   # [A]
    train=dict(pipeline=train_pipeline),
)

run_name = "hipad_nusc_pseudo_sensor_b_e3_nuim_stage1"
