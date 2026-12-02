# 수정(2026-11-23): 사용자 지시 "nuScenes 인지(지도 mAP·NDS·AMOTA·AMOTP) 향상, 추론은 카메라 + 언어 캐시 그대로" — 새 config.
#   기준 = LaQ-AD 최종 2단계 ../train_e3_nuim.py (1단계 EMA iter_43900_ema 에서 시작, 과제별 FFN·norm, '.plan.'/'.ego.' lr ×10,
#   EMA 0.9985/267 update_every 6, 1 GPU 8×6 G=6, 35,160 iter, 지도 정렬 선택적 Gaussian 잡음, fp16 정적 32 + neck bf16, 704×256).
#   그 config 를 상속하고 바꾸는 것은 학습 전용 셋뿐이다(설계 docs/nusc_perception_boost_20261123.md).
#   (1) model.type = PerceptionDistillSparseDetector(models/distill/perception_distill.py) — 학생 구조·매개변수는 그대로(새 매개변수 0 개),
#       동결 교사 = 레이더 토큰 1단계 EMA(results/hipad_nusc_token_radar_e3_nuim_stage1/iter_175600_ema.pth, val 1단계 EMA
#       mAP .4302 / NDS .5510 / 지도 .5709 / AMOTA .4151; 방위 오차 .439·속도 오차 .216) 의 마지막 층 검출·지도 예측을 학생 6 층에 증류.
#       교사 선택 규칙(사전): "인지만 학습한 단계(1단계) 체크포인트" — 2단계·MCMC 는 계획과 같이 학습해 인지가 흔들린다(관찰 (a)).
#   (2) 데이터셋 NuScenes3DFusionDataset + nuscenes_fusion_infos_train.pkl(nuscenes_infos_train.pkl 과 표본 28,130 개·순서·GT 상자 같음,
#       'radars' 키만 추가 — 11-23 확인) + 학습 파이프라인에 레이더 5 대 × 6 sweep 읽기(교사 입력 전용; 레이더 모델 학습과 같은 3 단계).
#   (3) custom_imports 에 등록 모듈 추가, run_name.
#   평가·추론: 기존 ../test_e3_nuim.py(일반 SparseDetector, 카메라 + 언어 캐시) 를 그대로 쓴다 — 이 config 로 평가하지 않는다.
#   체크포인트 키는 일반 언어 2단계와 같다(교사는 state_dict 밖).
_base_ = ["../train_e3_nuim.py"]

# ---- base 와 같은 값(재기재; 값 불변) ----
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

# ---- (3) 등록 모듈(상속 시 목록이 덮어써지므로 base 의 지도 정렬 잡음 등록을 함께 적는다) ----
custom_imports = dict(imports=["tools.perception_distill_register", "tools.plan_diffusion_map_register"], allow_failed_imports=False)

# ---- (1) 증류 ----
distill_teacher = dict(
    config="configs/nuscenes/token_radar/e3_nuim/stage1/train.py",
    checkpoint="results/hipad_nusc_token_radar_e3_nuim_stage1/iter_175600_ema.pth",
    num_stream_groups=6,   # 학생 학습 샘플러 스트림 그룹 수(= cumulative_iters 6)와 같게 — 교사 시간 뱅크도 그룹별
)
# 가중치 규칙(사전 고정, val 미사용): "증류 항의 크기 = 대응 GT 손실 크기의 0.5 배"(학습 시작점에서 train 으로 맞춤).
#   train 60 iter 진단(2단계 시작점 = 언어 1단계 EMA, 결과 폐기, 마지막 50 iter 평균; docs/nusc_perception_boost_20261123.md §4)에서
#   가중치 (1.0, 0.5, 0.5, 0.5) 일 때 증류/GT = 검출 분류 1.118/1.476, 상자 1.740/3.109, 지도 분류 1.792/0.140, 지도 선 0.462/0.674
#   → w = 기존 w × 0.5 × GT/증류 = (0.66, 0.45, 0.02, 0.36). 지도 분류는 학생 지도 분류가 train 에서 거의 수렴(GT 0.14)해
#   교사와의 불일치(1.79)가 상대적으로 커서 작은 가중치가 된다(검토 쟁점으로 문서에 남김).
#   상위 K: 검출 100(nuScenes 프레임당 55 m 안 GT 평균 ≈ 30~40 의 2~3 배), 지도 50(프레임당 GT 선 ≈ 10~20 의 2~5 배).
#   닫힌 선 판정(교사 선 시작·끝 거리) 클래스별 [횡단보도 1.0, 차선 0.5, 경계 0.5] m — train 60 iter 진단에서 GT 횡단보도의 닫힌 비율 77 %,
#   교사 횡단보도 시작·끝 거리 중앙값 0.46·75 % 분위 1.04 m(0.5 m 면 53 % 만 닫힘) → 1.0 m 에서 GT 비율과 맞춤. 차선·경계는 GT 닫힘 0~1 %.
distill_loss = dict(det_topk=100, map_topk=50, w_det_cls=0.66, w_det_box=0.45, w_map_cls=0.02, w_map_line=0.36,
                    gamma=2.0, map_closed_thr=[1.0, 0.5, 0.5], layers="all")
model = dict(type="PerceptionDistillSparseDetector", distill_teacher=distill_teacher, distill_loss=distill_loss)

# ---- (2) 레이더 점(교사 입력 전용) ----
token_pc_range = [-51.2, -51.2, -5.0, 51.2, 51.2, 3.0]
radar_points_pipeline = [   # configs/nuscenes/token_radar/e3_nuim/stage1/train.py 의 points_pipeline 과 같은 값
    dict(type="LoadRadarPointsMultiSweeps", sweeps_num=6, out_key="radar_points"),
    dict(type="PointsRangeFilterFusion", point_cloud_range=token_pc_range, keys=["radar_points"]),
    dict(type="FusionPointsToTensor", keys=["radar_points"]),
]
train_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="LoadPointsFromFile", coord_type="LIDAR", load_dim=5, use_dim=5),
    dict(type="ResizeCropFlipImage"),
    dict(type="MultiScaleDepthMapGenerator", downsample=strides[:num_depth_layers]),
    dict(type="BBoxRotation"),   # 항등(rot3d_range=[0,0]) — 레이더 점을 돌리지 않으므로 항등이어야 한다(스모크에서 확인)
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
               "radar_points"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "instance_id", "scene_token", "token", "stream_group"],
    ),
]
anno_root = "data/infos/"
data = dict(train=dict(type="NuScenes3DFusionDataset", ann_file=anno_root + "nuscenes_fusion_infos_train.pkl",
                       pipeline=train_pipeline))

run_name = "hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill"
