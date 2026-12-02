# 수정(2026-12-01): 사용자 결정 "C1 — 교사 연결 기여 후보" — 새 config. 갈래 G = ./s1_B.py + 지도 질의 → 교사 context 영상 토큰 기하 편향.
#   교사 경로: laq_cache/context 첫 1,080 토큰(6 캠 × 10 × 18 칸). 지도 행의 교차 어텐션 로짓에 −τ(q)·D_rel(투영 칸 거리) 를 더한다
#   (models/decoder/map_gap/qwen_geo.GeoQwenTokenAttn). 파이프라인에 교사 투영 행렬(TeacherCamMatNusc → teacher_l2i)을 더한다(tools/map_gap/cfg_pipes.py).
_base_ = ["./s1_B.py"]


def _pipes():
    from tools.map_gap.cfg_pipes import geo_pipelines
    return geo_pipelines("{{ fileDirname }}/s1_B.py", ctrl=None)


_P = _pipes()
train_pipeline = _P["train"]
data = dict(train=dict(pipeline=_P["train"]), val=dict(pipeline=_P["val"]), test=dict(pipeline=_P["test"]))
del _P
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNGeo",
    geo_detmap=None,
    geo_teacher=True,
    qwen_token_attn=dict(type="GeoQwenTokenAttn"),
)))
run_name = "map_gap_gate_s1_G"
