# 수정(2026-11-20, 사용자 지시 "nuScenes·NAVSIM EPDMS 향상 방법 추가"): 신규 파일(기존 소스 무수정).
"""NAVSIM 후보 선택기 — 모델이 낸 16 후보 각각의 EPDMS 하위 점수를 예측하고, 16 후보를 서로 비교(모드 간 self-attention)해
기대 EPDMS 가 가장 큰 후보를 고른다. 안전 필터(tools/navsim/safety_scorer, NC·DAC·TTC 실패 확률로 '거르기'만)의 일반화:
  (1) 곱 항 4 개(NC·DAC·DDC·TLC) 실패 확률 + 가중 항 4 개(EP·TTC·LK·HC) 기댓값을 모두 예측,
  (2) 후보 집합 단위(listwise) — 같은 장면의 다른 후보를 보고 판단,
  (3) 선택 = argmax 기대 EPDMS(EC 가중 0, navtrain 단일 프레임 정의와 같음 — 설계 노트 docs/navsim_subscore_scorer_20261116.md §1.1).
입력은 safety_scorer.common 과 같다(feat16 256-d, 궤적 8×2 정규화, −999 거부 표시, 장면 상대 특징 4 개). 모델 본체는 고정, 이미지 없음.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "safety_scorer"))
import common as C  # noqa: E402

MULT = ("nc", "dac", "ddc", "tlc")          # 곱 항 — 실패(<1) 확률을 예측
WEIGHTED = ("ep", "ttc", "lk", "hc")        # 가중 항 — 값(0~1) 기댓값을 예측
W = np.array([5.0, 5.0, 2.0, 2.0])          # EPDMS 가중(EC 0): (5·EP + 5·TTC + 2·LK + 2·HC) / 14


def targets(d):
    sub = d["sub"]
    fail = np.stack([(sub[..., C.HEAD_COL[h]] < 1.0) for h in MULT], -1).astype(np.float32)        # (n,16,4)
    mult_val = np.stack([sub[..., C.HEAD_COL[h]] for h in MULT], -1).astype(np.float32)           # 0 / 0.5 / 1
    reg = np.stack([sub[..., C.HEAD_COL[h]] for h in WEIGHTED], -1).astype(np.float32)            # (n,16,4) 0~1
    return fail, mult_val, reg


def epdms_from_sub(sub):
    """하위 점수 (…,8) → EPDMS(EC 가중 0). 라벨 epdms 와 같은 정의인지 학습 전에 단언하는 데 쓴다."""
    m = np.prod(np.stack([sub[..., C.HEAD_COL[h]] for h in MULT], -1), -1)
    w = np.stack([sub[..., C.HEAD_COL[h]] for h in WEIGHTED], -1) @ W / W.sum()
    return m * w


class Selector(nn.Module):
    def __init__(self, dq=256, dt=16, hidden=256, n_extra=C.N_EXTRA, layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.q_norm = nn.LayerNorm(dq)
        self.traj = nn.Sequential(nn.Linear(dt, 128), nn.ReLU(), nn.Linear(128, hidden))
        self.inp = nn.Sequential(nn.Linear(dq + hidden + 1 + n_extra, hidden), nn.ReLU(), nn.LayerNorm(hidden))
        enc = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(enc, layers)
        self.out_fail = nn.Linear(hidden, len(MULT))
        self.out_reg = nn.Linear(hidden, len(WEIGHTED))

    def forward(self, q, traj, veto, extra):
        # q (B,16,256) traj (B,16,16) veto (B,16) extra (B,16,4)
        h = self.inp(torch.cat([self.q_norm(q), self.traj(traj), veto[..., None], extra], -1))
        h = self.mix(h)
        return self.out_fail(h), self.out_reg(h)


def tensors(d):
    return (torch.from_numpy(d["feat"].astype(np.float32)), torch.from_numpy(d["traj"].astype(np.float32)),
            torch.from_numpy(d["veto"].astype(np.float32)), torch.from_numpy(C.extra_features(d)))


def expected_epdms(fail_logit, reg_logit):
    """기대 EPDMS ≈ Π(1 − p_fail) × Σ w·E[항]/Σw (항 사이 독립 가정 — 순위 매기기용)."""
    p = 1.0 / (1.0 + np.exp(-fail_logit))
    r = 1.0 / (1.0 + np.exp(-reg_logit))
    return np.prod(1.0 - p, -1) * (r @ W / W.sum())


def predict(model, d, batch=2048):
    q, t, v, x = tensors(d)
    fo, ro = [], []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(q), batch):
            f, r = model(q[i:i + batch], t[i:i + batch], v[i:i + batch], x[i:i + batch])
            fo.append(f); ro.append(r)
    return torch.cat(fo).numpy(), torch.cat(ro).numpy()


def choose(score, veto, sel):
    """거부(−999)된 후보는 고르지 않는다(장면의 16 개가 모두 거부면 모델 선택 유지 — 배치된 규칙과 같음)."""
    s = np.where(veto, -np.inf, score)
    new = s.argmax(1)
    allv = veto.all(1)
    new[allv] = sel[allv]
    return new
