# 수정(2026-11-24): 사용자 지시 "nuScenes 인지 짧은 2단계 시험" 통과 시 본 학습용 — 새 config(35,160 iter).
#   ./train_e3_nuim_rdistill.py 와 w_map_cls 하나만 다르다: 0.02 → 0.33(근거 ../pilot_6k/arm2_rdistill_mapcls033.py).
_base_ = ["./train_e3_nuim_rdistill.py"]
model = dict(distill_loss=dict(w_map_cls=0.33))
run_name = "hipad_nusc_laq_v2_teacher_stage2_e3_nuim_rdistill_mapcls033"
