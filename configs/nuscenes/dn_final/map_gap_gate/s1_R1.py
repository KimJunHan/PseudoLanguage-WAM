# 수정(2026-12-01): 사용자 결정 "R1 — det↔map 기하 편향 복원" — 새 config(재현 수정, 기여 아님). ./s1_B.py 와 디코더만 다르다.
#   gnn 연산(6 개)마다 SeparateAttention([[det],[map]]) 뒤에 det+map 통합 self-attention + 편향 −τ(q)·D 를 붙인다
#   (models/decoder/map_gap/decoder_geo.py · geo_attn.GeoDetMapAttention, 거리·τ 정의 = 상류 get_distance_attn_mask).
#   attn_drop 0.1 = gnn 의 MultiheadFlashAttention 과 같은 값.
_base_ = ["./s1_B.py"]
model = dict(head=dict(onedecoder_head=dict(
    type="SparseOneDecoderDNGeo",
    geo_detmap=dict(type="GeoDetMapAttention", embed_dims=256, num_heads=8, attn_drop=0.1, proj_drop=0.0),
    geo_teacher=False,
)))
run_name = "map_gap_gate_s1_R1"
