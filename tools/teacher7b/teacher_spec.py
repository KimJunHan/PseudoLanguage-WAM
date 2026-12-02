# 수정(2026-11-25): 교사 7B 전환 준비 — 새 파일. 교사 VLM 사양 한 곳 정의(2B 결과 재현 유지 + 7B 매개변수화).
"""기존 소스는 2B 를 하드코딩한다(sft_common.BASE_QWEN, 토크나이저 경로 ckpts/qwen2-vl-2b, 학생 config hidden_dim/qwen_hidden_dim 1536,
캐시 루트 data/<ds>/laq_cache). 7B 경로는 기존 파일을 고치지 않고 이 사양 + 새 config(configs/teacher7b/) + 새 래퍼로만 연다.

값 출처(2026-11-25 확인): 두 모델 config.json, 토크나이저 파일 sha256 비교(tokenizer.json·vocab·merges·chat_template·preprocessor 동일).
  layer 18 = 28 층 중 18 (두 모델 모두 28 층 → 상대 깊이 0.64 동일). 7B 는 lm_head 를 묶지 않는다(tie_word_embeddings=False) —
  SFT·병합에서 새 특수 토큰의 lm_head 행을 따로 학습·저장해야 한다(문서 §3 위험 R1).
"""
TEACHERS = {
    "2b": dict(path="/home1/irteam/data-vol1/src/HiP-AD/ckpts/qwen2-vl-2b", hidden=1536, layers=28, layer=18,
               heads=12, kv_heads=2, tie_word_embeddings=True, vocab_rows=151936, cache_suffix="",
               params_b=2.21),
    "7b": dict(path="/home/irteam/.cache/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct/snapshots/"
                    "eed13092ef92e448dd6875b2a00151bd3f7db0ac", hidden=3584, layers=28, layer=18,
               heads=28, kv_heads=4, tie_word_embeddings=False, vocab_rows=152064, cache_suffix="_q7b",
               params_b=8.29),
}

# 학생 쪽 교사 캐시 루트 대응(2B → 7B). 7B 캐시는 새 폴더에만 쓴다(2B 캐시 보존).
CACHE_ROOT_MAP = {
    "data/nuscenes/laq_cache": "data/nuscenes/laq_cache_q7b",
    "data/navsim/laq_cache": "data/navsim/laq_cache_q7b",
    "data/navsim/laq_cache_tailfix_20261119": "data/navsim/laq_cache_q7b",          # 7B 는 처음부터 꼬리 묶음 수정판(배치 16 복제)으로 만든다
    "data/navsim/laq_cache_navhard": "data/navsim/laq_cache_navhard_q7b",
    "data/navsim/laq_cache_navhard_tailfix_20261119": "data/navsim/laq_cache_navhard_q7b",
    "data/bench2drive/laq_cache": "data/bench2drive/laq_cache_q7b",
    "data/bench2drive/laq_cache_tailfix_20261119": "data/bench2drive/laq_cache_q7b",
}


def cache_bytes_per_sample(total_tokens, hidden):
    """bf16 은닉 + uint8 마스크(파일 머리 제외)."""
    return total_tokens * (hidden * 2 + 1)
