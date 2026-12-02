# 수정(2026-11-30): 사용자 지시 "nuScenes 개선 다른 방향(GPU2)" — 새 config. 관문 처리 갈래 E = ./arm_base.py + 언어 앙상블 교사 지도 증류.
#   바뀌는 것: model.type(EnsembleMapDistillSparseDetector, 새 매개변수 0 개), 동결 교사 3 개(11-25 앙상블 진단과 같은 세 언어 1단계 EMA),
#   증류 가중치(11-23 사전 규칙 값 그대로: 지도 분류 0.02·선 0.36, 상위 K 50, 닫힌 선 문턱 [1.0, 0.5, 0.5] m; 검출 증류 0), custom_imports, run_name.
_base_ = ["./arm_base.py"]

custom_imports = dict(imports=["tools.plan_diffusion_map_register", "tools.nusc_pilot_register", "tools.ens_map_distill_register"],
                      allow_failed_imports=False)
_S1 = "configs/nuscenes/v2_teacher/stage1/"
distill_teachers = [
    dict(config=_S1 + "train_e3_nuim_ddp4.py", checkpoint="results/hipad_nusc_laq_v2_teacher_stage1_e3_nuim_ddp4/iter_43900_ema.pth", num_stream_groups=6),
    dict(config=_S1 + "train_e3_ddp4.py", checkpoint="results/hipad_nusc_laq_v2_teacher_stage1_e3_ddp4/iter_43900_ema.pth", num_stream_groups=6),
    dict(config=_S1 + "train_e0_nuim_ddp4.py", checkpoint="results/hipad_nusc_laq_v2_teacher_stage1_e0_nuim_ddp4/iter_43900_ema.pth", num_stream_groups=6),
]
distill_loss = dict(det_topk=100, map_topk=50, w_det_cls=0.0, w_det_box=0.0, w_map_cls=0.02, w_map_line=0.36,
                    gamma=2.0, map_closed_thr=[1.0, 0.5, 0.5], layers="all")
model = dict(type="EnsembleMapDistillSparseDetector", distill_teachers=distill_teachers, distill_loss=distill_loss)
run_name = "ensmap_gate_arm_ens"
