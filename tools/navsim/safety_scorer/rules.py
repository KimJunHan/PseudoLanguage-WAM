# 수정(2026-11-17): heads_v3 선택 규칙 — 신규 파일(기존 소스 무수정). rule_search.py(보정 분할 선택)와 이후 보류 평가가 같은 함수를 쓴다.
"""입력: p (n,16,H) 보정된 실패 확률, resc (n,16) rescore 후 점수, veto (n,16) bool(−999), sel (n,) 현재 선택, L (n,16) 끝점 거리(m).
risk_m = 1 − Π_h (1 − p_mh) (헤드 독립 가정의 '하나라도 실패' 확률).
공통: top = sel. risk_top < τ 이면 그대로. 아니면 후보 C = {m : ¬veto_m ∧ risk_m ≤ risk_top − δ}. C 가 비면 그대로.
  A(여유 규칙): C 안 resc 최대.
  B(EP 인지): C 안 resc_m + λ·(L_m − L_top)/max(L_top, 1 m) 최대 — 느린 모드로 바꾸는 진행 손실을 점수로 깎는다.
  T(heads_v2 규칙, 비교용): 헤드별 문턱 th, unsafe = ∃h p_h ≥ th_h; top 이 unsafe 이면 ¬veto ∧ ¬unsafe 중 resc 최대."""
import numpy as np


def risk(p):
    return 1.0 - np.prod(1.0 - p, -1)


def rule_margin(p, resc, veto, sel, L, tau, delta, lam=None):
    n = len(sel)
    ar = np.arange(n)
    r = risk(p)
    rt = r[ar, sel]
    flag = rt >= tau
    C = ~veto & (r <= rt[:, None] - delta)
    if lam is None:
        score = resc
    else:
        Lt = L[ar, sel][:, None]
        score = resc + lam * (L - Lt) / np.maximum(Lt, 1.0)
    alt = np.where(C, score, -np.inf).argmax(1)
    return np.where(flag & C.any(1), alt, sel)


def rule_thresh(p, resc, veto, sel, th):
    ar = np.arange(len(sel))
    unsafe = (p >= np.asarray(th)).any(-1)
    flag = unsafe[ar, sel]
    S = ~veto & ~unsafe
    alt = np.where(S, resc, -np.inf).argmax(1)
    return np.where(flag & S.any(1), alt, sel)


def apply(name, params, p, resc, veto, sel, L):
    if name == "A":
        return rule_margin(p, resc, veto, sel, L, params["tau"], params["delta"])
    if name == "B":
        return rule_margin(p, resc, veto, sel, L, params["tau"], params["delta"], params["lam"])
    if name == "T":
        return rule_thresh(p, resc, veto, sel, params["th"])
    raise ValueError(name)


def stats(new, sel, E, sub):
    ar = np.arange(len(sel))
    return dict(epdms=float(E[ar, new].mean() * 100), ep=float(sub[ar, new, 4].mean() * 100), nc=float(sub[ar, new, 0].mean() * 100),
                dac=float(sub[ar, new, 1].mean() * 100), ttc=float(sub[ar, new, 5].mean() * 100), override=float((new != sel).mean()))
