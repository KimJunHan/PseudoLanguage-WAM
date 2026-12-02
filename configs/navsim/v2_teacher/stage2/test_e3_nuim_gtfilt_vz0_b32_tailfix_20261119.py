# 수정(2026-11-19): 평가 전용 — ./test_e3_nuim_gtfilt_vz0_b32.py 와 같고 평가(val·test) 교사 캐시 루트만
#   data/navsim/laq_cache_tailfix_20261119(샤드 끝 짧은 배치 31 표본을 배치 16 재생성 값으로 바꾼 링크 루트)로 바꾼다.
#   mmcv 는 부모 파싱 때 data.val/test.pipeline 을 목록으로 고정하므로 test_pipeline 전체를 다시 적고 data.val/test 에 다시 넣는다.
#   train_pipeline·teacher_loader(학습)·모델·평가 설정·ann_file·ego_input_file 은 그대로(해석된 config diff 로 확인:
#   results/teacher_cache_tailfix_20261119/cfg/). 학습에 쓰지 말 것.
_base_ = ["./test_e3_nuim_gtfilt_vz0_b32.py"]
det_class_names = ["vehicle", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
teacher_folders = ["context", "detection", "tracking", "motion", "map", "plan", "action"]
teacher_cache_root_eval = "data/navsim/laq_cache_tailfix_20261119"
teacher_loader_eval = dict(type="LoadTeacherCacheNusc", cache_root=teacher_cache_root_eval, folders=teacher_folders, hidden_dim=1536,
                           expect_lens=None,
                           meta_expect={f: dict(prompt_mode="B", teacher_chain_verified=True, constrained_decoding="answer_grammar_v1")
                                        for f in teacher_folders})
test_pipeline = [
    dict(type="LoadMultiViewImageFromFiles", to_float32=True),
    dict(type="ResizeCropFlipImage"),
    dict(type="BEVObjectRangeFilter", point_cloud_range=[-50.0, -50.0, -5.0, 50.0, 50.0, 3.0]),
    dict(type="InstanceNameFilter", classes=det_class_names),
    dict(type="NormalizeMultiviewImage", **img_norm_cfg),
    teacher_loader_eval,
    dict(type="NuScenesSparse4DAdaptor"),
    dict(type="Collect",
         keys=["img", "qwen_hidden", "qwen_mask", "qwen_type", "gt_bboxes_3d", "gt_labels_3d", "timestamp", "projection_mat",
               "image_wh", "ego_status", "gt_ego_fut_cmd", "ego_input"],
         meta_keys=["T_global", "T_global_inv", "timestamp", "scene_token", "token"]),
]
data = dict(val=dict(pipeline=test_pipeline), test=dict(pipeline=test_pipeline))
