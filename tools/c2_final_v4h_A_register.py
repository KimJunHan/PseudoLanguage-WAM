# 수정(2026-12-03): 추론 경량화 A — 새 파일. C2-R+E 등록(tools.c2_re_register) + 선택 A 학생 로더(LoadTeacherCacheNuscLightA) 등록.
import importlib
import sys

import tools.c2_re_register  # noqa: F401

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.encoder.vl_tokens_cache.loading_light_a")
importlib.import_module(_base + ".models.decoder.language_fusion.qwen_token_attn_rh")   # 수정(2026-12-03): reghead 은닉 C1 입력
