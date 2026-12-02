# 수정(2026-11-24): 사용자 지시 "증류 헝가리안 정합의 분류 비용을 교사 확률 가중 합으로(지도·검출)" — 새 config(2단계, 35,160 iter).
#   ./train_e3_nuim_rdistill.py 와 다른 것은 학생 래퍼 클래스 하나뿐:
#   model.type = SoftMatchPerceptionDistillSparseDetector(models/distill/soft_match.py; 정합 분류 비용 Σ_c t_c·(pos_c − neg_c)).
#   교사·증류 가중치(0.66/0.45/0.02/0.36)·상위 K·닫힌 선 문턱·레이더 점·데이터셋·학습 설정은 그대로. 근거 docs/nusc_softmatch_distill_20261124.md.
#   custom_imports 는 상속 시 목록이 덮어써지므로 지도 정렬 잡음 등록을 함께 적는다.
_base_ = ["./train_e3_nuim_rdistill.py"]
custom_imports = dict(imports=["tools.softmatch_distill_register", "tools.plan_diffusion_map_register"], allow_failed_imports=False)
model = dict(type="SoftMatchPerceptionDistillSparseDetector")
run_name = "hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill_softmatch"
