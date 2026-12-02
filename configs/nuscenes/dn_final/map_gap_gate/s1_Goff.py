# 수정(2026-12-01): 사용자 결정 "C1 — 교사 끔 대조" — 새 config. ./s1_G.py 와 같고 교사 은닉 값을 0 으로 둔다(길이·마스크·유형·기하 같음, 학습·평가 같음).
_base_ = ["./s1_G.py"]


def _pipes():
    from tools.map_gap.cfg_pipes import geo_pipelines
    return geo_pipelines("{{ fileDirname }}/s1_B.py", ctrl=dict(mode="zero"))


_P = _pipes()
train_pipeline = _P["train"]
data = dict(train=dict(pipeline=_P["train"]), val=dict(pipeline=_P["val"]), test=dict(pipeline=_P["test"]))
del _P
run_name = "map_gap_gate_s1_Goff"
