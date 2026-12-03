# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02): 데이터셋 공통 선택 스택 — 온라인(폐쇄 루프) 실행부. 오프라인 core.sequential 과 같은 함수를 한 틱씩 부른다.
"""SelStackRuntime(dir): dir 에 학습된 구성 요소(오프라인 fit 산출)를 읽는다 —
  stack.json {tau, delta, lam, theta, groups, K, T, dt, frame_dt, traj_off, traj_scale, rect}, safety.pt(SafetyHeads state_dict + temps),
  ec_pen.pkl(GBDT), judge.pkl(core.Bag 또는 없음).
step(row, t_s) → 고른 후보 번호. row = 한 틱 자료(core 와 같은 키, 앞 차원 없음): poses (K,T,3) x 전진 자차 좌표, traj, feat (K,256), raw, resc,
  sel, veto, L, cmd, ego (7,) 전역 [x, y, h, vx, vy, ax, ay], af (K,13).
직전 = frame_dt(±0.05 s) 앞의 틱(그 틱에서 이 스택이 실제로 고른 후보). 폐쇄 루프 틱이 더 촘촘하면 과거 기록에서 찾는다(없으면 직전 없음 = 규칙 A 만).
"""
import json
import os
import pickle  # 신뢰 자료: 이 저장소 fit 산출(sklearn 모델)

import numpy as np

from . import core as K
from . import geom as G


class SelStackRuntime:
    def __init__(self, d):
        import torch
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "navsim", "safety_scorer"))
        import common as C
        self.cfg = json.load(open(os.path.join(d, "stack.json")))
        ck = torch.load(os.path.join(d, "safety.pt"), map_location="cpu", weights_only=True)
        self.sh = C.SafetyHeads(dt=int(ck["dt"]), n_heads=int(ck["n_heads"])); self.sh.load_state_dict(ck["state_dict"]); self.sh.eval()
        self.temps = np.asarray(ck["temps"], np.float64)
        self.ecm = pickle.load(open(os.path.join(d, "ec_pen.pkl"), "rb"))
        jp = os.path.join(d, "judge.pkl")
        self.judge = pickle.load(open(jp, "rb")) if os.path.exists(jp) and np.isfinite(self.cfg["theta"]) else None
        self.hist = []   # (t_s, row, pick)

    def _p(self, row):
        import torch
        with torch.no_grad():
            z = self.sh(torch.as_tensor(row["feat"], dtype=torch.float32), torch.as_tensor(row["traj"].reshape(len(row["feat"]), -1), dtype=torch.float32),
                        torch.as_tensor(row["veto"], dtype=torch.float32)).numpy()
        return 1 / (1 + np.exp(-z / self.temps))

    def step(self, row, t_s):
        c = self.cfg
        prev = None
        for (tp, rp, kp) in reversed(self.hist):
            if abs((t_s - tp) - c["frame_dt"]) <= 0.05:
                prev = (rp, kp); break
            if t_s - tp > c["frame_dt"] + 0.05:
                break
        rows = [prev[0], row] if prev else [row]
        D = {k: np.stack([r[k] for r in rows]) for k in ("poses", "traj", "feat", "raw", "resc", "sel", "veto", "L", "cmd", "ego", "af")}
        # 수정(2026-12-02 18:5x): 지도 mf·교사 답 lf(·섞기 lfS) 묶음이 행에 있으면 함께 쌓는다(nuScenes 판정기 묶음 = NAVSIM pcm_ag_lang)
        for k in ("mf", "lf", "lfS"):
            if k in row:
                D[k] = np.stack([r[k] for r in rows])
        D["tokens"] = np.arange(len(rows)).astype(str)
        D["prev"] = np.array([-1, 0]) if prev else np.array([-1])
        p = np.stack([self._p(r) for r in rows]); risk = K.risk_of(p)
        Kc = D["resc"].shape[1]
        pen = np.full((len(rows), Kc, Kc), np.nan)
        if prev:
            F = np.full((2, Kc, Kc, G.N_KIN), np.nan, np.float32)
            F[1, prev[1]] = G.kin_features(D, 1, prev[1], dt=c["dt"], sh=int(round(c["frame_dt"] / c["dt"])))
            pen[1, prev[1]] = self.ecm.predict_proba(F[1, prev[1]])[:, 1]
        P = K.prep(D, p)
        # 직전 틱의 선택을 고정한 채 이번 틱만 고른다(오프라인 sequential 의 한 걸음과 같은 식)
        i = len(rows) - 1; idx = np.array([i])
        pn = pen[idx, prev[1]] if prev else np.full((1, Kc), np.nan)
        cc = K.ec_select_vec(D, idx, risk, c["tau"], c["delta"], pn, c["lam"])
        pick = int(cc[0])
        if self.judge is not None:
            X = K.feats(D, p, P, idx, cc, pn, tuple(c["groups"]))
            g = self.judge.predict(X.reshape(Kc, -1)).reshape(1, Kc)
            g[0, pick] = -np.inf; g[D["veto"][idx]] = -np.inf
            g[risk[idx] > np.maximum(risk[i, pick], c["tau"])] = -np.inf
            m = int(np.argmax(g[0]))
            if np.isfinite(g[0, m]) and g[0, m] > c["theta"]:
                pick = m
        self.hist.append((t_s, row, pick))
        self.hist = [h for h in self.hist if t_s - h[0] <= c["frame_dt"] + 0.2]
        return pick, dict(c=int(cc[0]), risk_pick=float(risk[i, pick]), has_prev=bool(prev))
