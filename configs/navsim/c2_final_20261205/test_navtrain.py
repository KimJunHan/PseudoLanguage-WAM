# 수정(2026-12-05): NAVSIM C2 최종 — navtrain 덤프(MCMC 정답·선택 스택) 전용 평가 config. test.py 와 같고 교사 기하는 navtrain npz 만
#   (navtest·navhard npz 가 아직 없어도 navtrain 덤프가 돌도록; 모델·추론 동일).
_base_ = ["./test.py"]
model = dict(head=dict(onedecoder_head=dict(c2r=dict(geom="results/ggs_20261201/teacher_geom_navtrain.npz"))))
