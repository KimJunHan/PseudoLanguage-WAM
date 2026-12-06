# 수정(2026-12-06): B2D 통합 C2 최종 등록(새 파일) — B2D 교사 캐시 로더 + 계획 확산(지도 정렬) + 검출 DN + nuScenes C2-R+E 등록(무수정)
#   + B2D MCMC SFT 데이터셋(Bench2DriveSFTDataset) + B2D 하위 클래스(models/decoder/c2_b2d). 사전 등록 초안 docs/c2_final_b2d_prereg_20261206.md.
import importlib
import sys

import tools.b2d_teacher_register  # noqa: F401
import tools.plan_diffusion_map_register  # noqa: F401
import tools.det_dn_register  # noqa: F401
import tools.c2_re_register  # noqa: F401
import tools.b2d_mcmc_sft_register  # noqa: F401

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
importlib.import_module(_base + ".models.decoder.c2_b2d.c2_b2d_decoder")
