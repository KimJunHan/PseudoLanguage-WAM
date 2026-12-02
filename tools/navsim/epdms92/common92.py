# 신규(2026-11-27): NAVSIM navtest EPDMS ≥ 92 작업 공통부. 기존 소스 무수정(epdms90 의 switch_lib·tune_switch·fit_and_held 함수를 그대로 부름).
"""현재 최종(규칙 A + EC 벌점 선택 + 교체 판정기 switch_s{seed}.pkl) 을 navtrain 분할에서 재현하고, 진단용 표(직전 실제 선택 고정 token EPDMS)를 만든다."""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "epdms90"))
import switch_lib as SL  # noqa: E402
import tune_switch as TS  # noqa: E402
import fit_and_held as FH  # noqa: E402
from switch_lib import E  # noqa: E402

W90 = TS.W
FINAL = os.path.join(W90, "final")
OUT = "results/navsim_epdms92_20261127"
CATS = ["nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc", "ec"]


def ec_model_lam():
    import json
    ecsel = json.load(open(os.path.join(TS.ECROOT, "select_s0", "chosen.json")))
    ec_model = pickle.load(open(os.path.join(TS.ECROOT, "select_s0", "learned_head.pkl"), "rb"))["model"]   # 프로젝트 산출물
    return ec_model, ecsel["lam"]


def load_held(seed, ec_model):
    d = SL.load_multi(FH.held_dirs(seed), os.path.join(W90, "chains_ext.npz"), "held", os.path.join(W90, "ego_infos_ext.npz"))
    EC = SL.ec_tables(d, os.path.join(W90, "tables", f"ec_held_s{seed}.npz"))
    risk, p = E.safety_risk(d, os.path.join(TS.HEADS[seed], "heads_x", "heads.pt"))
    pen = SL.ec_pen_table(ec_model, SL.kin_all(d))
    return d, EC, risk, p, pen


def final_pick(d, risk, p, pen, rule, lam, sw):
    Cij, Gij = SL.precompute(d, risk, p, rule, pen, lam, sw["model"], sw["pca"], tuple(sw["groups"]))
    base = SL.fast_sequential(d, risk, rule, Cij, None, 0.0)
    new, cc = SL.fast_sequential(d, risk, rule, Cij, Gij, float(sw["theta"]), None if sw["restrict"] == "none" else sw["restrict"], return_c=True)
    return base, new, cc, Cij, Gij


def attribute_sub(sub, ec):
    """sub (n,8) 선택 후보 하위 점수, ec (n,) (NaN = 직전 없음) → (n,9) 손실 귀속(합 = 1 − EPDMS)."""
    n = len(sub)
    A = np.zeros((n, 9))
    has = np.isfinite(ec)
    W = np.where(has, 16.0, 14.0)
    tot = 5 * sub[:, 4] + 5 * sub[:, 5] + 2 * sub[:, 6] + 2 * sub[:, 7] + np.where(has, 2 * np.nan_to_num(ec), 0)
    mult = sub[:, :4]
    e = mult.prod(1) * tot / W
    mf = (mult < 1).any(1)
    first = np.argmax(mult < 1, 1)
    A[np.where(mf)[0], first[mf]] = 1 - e[mf]
    ok = ~mf
    A[ok, 4] = 5 * (1 - sub[ok, 4]) / W[ok]; A[ok, 5] = 5 * (1 - sub[ok, 5]) / W[ok]
    A[ok, 6] = 2 * (1 - sub[ok, 6]) / W[ok]; A[ok, 7] = 2 * (1 - sub[ok, 7]) / W[ok]
    A[ok, 8] = np.where(has[ok], 2 * (1 - np.nan_to_num(ec[ok])) / W[ok], 0)
    assert np.allclose(A.sum(1), 1 - e, atol=1e-9)
    return A, e
