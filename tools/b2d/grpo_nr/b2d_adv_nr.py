# 수정(2026-12-02): B2D GRPO = NAVSIM safe 레시피 — 이점 계산은 NAVSIM tools/navsim/grpo/advantage.py(무수정) 를 별도 모듈 인스턴스로 읽어
#   구조 값만 B2D 로 바꾼다: 경유점 T 8 → 6, 분류 모드 16 → 48. 규칙(단계 ①–④, RLOO, G0 커널·u, 사전 커널, ④ c, ③ L_g)은 같은 코드.
"""NAVSIM advantage 를 B2D(T = 6, 48 모드)로 쓰는 얇은 판.

- 모듈 사본(importlib)으로 읽어 전역 T = 6 으로 둔다(prior_w·g0_w·primary_failure·scene_advantage 가 전역 T 를 읽음).
  G0 커널 shape 는 NAVSIM 과 같은 15 칸(Δ = −7..7) 형식이고 B2D 에서는 Δ = −5..5 만 쓰인다(바깥 칸은 sensitivity 가 가까운 값으로 채움).
- cls_target: 16 → 48 모드(같은 softmax(r/τ_c) 규칙, rescore 마스크 없음 — B2D 선택 logit 에는 −999 rescore 가 없다).
- build_scene: n_det = 48.
- guide_target: ③ 안내 = PDM 궤적 없음(B2D) → 사람(GT) 궤적, r* = 사람 궤적 보상(같은 보상 함수로 채점한 값).
"""
import importlib.util
import os
from pathlib import Path

import numpy as np

_P = Path(os.path.abspath(__file__)).parents[2] / "navsim" / "grpo" / "advantage.py"
_spec = importlib.util.spec_from_file_location("advantage_b2d_t6", _P)
AD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(AD)
AD.T = 6
N_MODE = 48


def _cls48(e, rescored_logits=None, sentinel_mask=None, tau_c=AD.TAU_C):
    e = np.asarray(e, np.float64)
    if e.shape != (N_MODE,):
        raise ValueError(f"r48 모양 {e.shape}")
    if not np.isfinite(e).all():
        return np.zeros(N_MODE), False, "epdms_invalid"
    z = e / tau_c
    z = np.exp(z - z.max())
    return z / z.sum(), True, "ok"


AD.cls_target = _cls48
weighted_reward = AD.weighted_reward
load_kernel = AD.load_kernel
primary_failure = AD.primary_failure
KTYPES = AD.KTYPES
EQ_TOL = AD.EQ_TOL


def build_scene(tok, out, M, G, mu48, gt, r_human):
    """채점 출력(후보 = [ξ=0 48, M×G]) → AD.scene_advantage 입력. ③ 안내 = 사람 궤적만(ref_epdms = 0 으로 PDM 분기를 닫음)."""
    sc = AD.build_scene(tok, dict(epdms=out["r"], fail_idx=out["fail_idx"], fail_wp=out["fail_wp"], coll_front=out["coll_front"],
                                  min_obj_dist_fs_m=out["min_obj_dist_fs_m"], lat_dev_wp_m=out["lat_dev_wp_m"]),
                        M=M, G=G, n_det=N_MODE, mu16=mu48)
    sc["guide"] = dict(ref_traj=np.asarray(gt), ref_epdms=0.0, human_traj=np.asarray(gt), human_epdms=float(r_human))
    return sc


def scene_advantage(scene, variant="Full", kernel=None):
    return AD.scene_advantage(scene, variant, kernel)
