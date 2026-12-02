# 수정(2026-12-01): 사용자 결정 "C1 — 교사 섞기 대조" — 새 config. ./s1_G.py 와 같고 교사 캐시만 장면 단위로 어긋난 표본에서 읽는다
#   (Sattolo 순열·고정점 0, results/nusc_map_gap_gate_20261201/teacher_derangement_s20261201.json, 학습·평가 같은 표). 기하(teacher_l2i)는 자기 표본 값.
_base_ = ["./s1_G.py"]


def _pipes():
    from tools.map_gap.cfg_pipes import geo_pipelines
    return geo_pipelines("{{ fileDirname }}/s1_B.py",
                         ctrl=dict(mode="shuffle", map_file="results/nusc_map_gap_gate_20261201/teacher_derangement_s20261201.json"))


_P = _pipes()
train_pipeline = _P["train"]
data = dict(train=dict(pipeline=_P["train"]), val=dict(pipeline=_P["val"]), test=dict(pipeline=_P["test"]))
del _P
run_name = "map_gap_gate_s1_Gshuf"
