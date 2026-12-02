# 수정(2026-11-19): 새 파일 — 평가 전용. ./test_e3_nuim.py 와 같고, val/test 파이프라인의 교사 캐시 루트만
#   data/bench2drive/laq_cache_tailfix_20261119(원본 캐시 심볼릭 링크 + 교사 B 샤드 끝 9 표본을 배치 16 재생성 값으로 교체;
#   docs/b2d_foldB_tailbatch_fix_20261119.md)로 바꾼다. 학습 파이프라인(train_pipeline·teacher_loader)은 원본 루트 그대로.
#   mmcv 는 상속 config 의 data.val/test.pipeline 을 부모 파싱 때 목록으로 고정하므로, test_pipeline 전체를 다시 적고
#   data.val/test.pipeline 에 다시 넣는다(목록은 병합되지 않고 통째로 바뀜).
_base_ = ["./test_e3_nuim.py"]

teacher_cache_root_eval = "data/bench2drive/laq_cache_tailfix_20261119"   # 수정(2026-11-19): 평가 전용 캐시 루트
det_class_names = ["car", "van", "truck", "bicycle", "traffic_sign", "traffic_cone", "traffic_light", "pedestrian", "others"]
point_cloud_range = [-15.0, -30.0, -2.0, 15.0, 30.0, 2.0]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
teacher_folders = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
teacher_loader_eval = dict(type="LoadTeacherCacheB2D", cache_root=teacher_cache_root_eval, folders=teacher_folders,
                           hidden_dim=1536, expect_lens=None,
                           meta_expect={f: dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
                                        for f in teacher_folders},
                           keyframe_stride=5)
test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="ResizeCropFlipImage"),
    dict(type="BEVObjectRangeFilter", point_cloud_range=point_cloud_range),
    dict(type="InstanceNameFilter", classes=det_class_names),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    teacher_loader_eval,
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "gt_bboxes_3d", "gt_labels_3d", "timestamp", "projection_mat",
               "image_wh", "ego_status", "gt_ego_fut_cmd", "gt_ego_fut_trajs_2hz", "gt_ego_fut_masks_2hz", "gt_attr_labels",
               "target_point", "ego_input"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "scene_token", "token"],
    ),
]
data = dict(
    val=dict(pipeline=test_pipeline),
    test=dict(pipeline=test_pipeline),
)
