# 수정(2026-12-01): 사용자 결정 "C1" — 새 평가 config. 갈래 Gshuf: ./test_s1_B.py + C1 디코더·교사 기하 파이프라인(학습 config ./s1_Gshuf.py 와 같은 교사 처리).
_base_ = ["./test_s1_B.py"]


def _pipes():
    from tools.map_gap.cfg_pipes import geo_pipelines
    return geo_pipelines("{{ fileDirname }}/test_s1_B.py", ctrl=dict(mode="shuffle", map_file="results/nusc_map_gap_gate_20261201/teacher_derangement_s20261201.json"))


_P = _pipes()
data = dict({k: dict(pipeline=v) for k, v in _P.items()})
del _P
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNGeo", det_denoising=dict(enabled=False),
    geo_detmap=None, geo_teacher=True,
    qwen_token_attn=dict(type="GeoQwenTokenAttn"),
)))
run_name = "map_gap_gate_s1_Gshuf"
