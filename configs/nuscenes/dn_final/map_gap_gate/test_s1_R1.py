# 수정(2026-12-01): 사용자 결정 "R1" — 새 평가 config. ./test_s1_B.py + R1 디코더(DN 은 평가에 없음 → det_denoising 끔).
_base_ = ["./test_s1_B.py"]
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNGeo", det_denoising=dict(enabled=False),
    geo_detmap=dict(type="GeoDetMapAttention", embed_dims=256, num_heads=8, attn_drop=0.1, proj_drop=0.0),
    geo_teacher=False,
)))
run_name = "map_gap_gate_s1_R1"
