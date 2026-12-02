# 신규(2026-11-23): EC 일관성 선택 공통부 — 쌍 EC 계산, 자료 적재, 인과 순차 선택, 운동학 쌍 특징. 기존 소스 무수정.
"""
EC(two_frame_extended_comfort) 정의(공식 scene_aggregator._compute_two_frame_comfort + pdm_comfort_metrics.ego_is_two_frame_extended_comfort):
  o = round((start_t − start_{t−1}) / 0.1), 현재 후보 상태 [:-o] 와 직전 프레임 배포 궤적 상태 [o:] 의 겹침에서
  가속도 크기·저크·요 각속도·요 각가속도 특징 차의 RMS 가 각각 ≤ 0.7 / 0.5 / 0.1 / 0.1 이면 1, 아니면 0.
  extract_features 는 궤적마다 독립(시간축 savgol)이므로, 현재 16 후보·직전 16 후보의 특징을 따로 구한 뒤 쌍마다 RMS 를 내면
  16 × 16 EC 행렬이 공식과 같은 값이 된다(pair_ec_matrix — check_pair_ec 로 grpo_scorer._two_frame_ec 와 대조).
EPDMS(token) = NC·DAC·DDC·TLC × (5EP + 5TTC + 2LK + 2HC + 2EC) / 16, 직전 프레임이 없으면 EC 항과 가중 2 를 뺀 /14 (공식 compute_final_scores).
선택 규칙(인과): 사슬을 시각 순으로 훑으며 t 의 선택이 t−1 에서 **이 규칙이 실제로 고른** 후보에만 의존한다.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "safety_scorer"))
import common as C  # noqa: E402
import rules as RU  # noqa: E402

TH = dict(acceleration=0.7, jerk=0.5, yaw_rate=0.1, yaw_accel=0.1)   # pdm_comfort_metrics.py:36–39
INTERVAL = 0.1
SUB = ["nc", "dac", "ddc", "tlc", "ep", "ttc", "lk", "hc"]


# ------------------------------------------------------------------ 정확 EC (navsim env 또는 hipad env 의 navsim 패키지 필요)
def _features(states, o, cur):
    from navsim.planning.simulation.planner.pdm_planner.scoring import pdm_comfort_metrics as CM
    s = states[:, :-o] if cur else states[:, o:]
    ts = np.arange(s.shape[1]) * INTERVAL
    return CM.extract_features(np.ascontiguousarray(s), ts)


def pair_ec_matrix(cur_states, prev_states, dt_s):
    """cur_states (K,41,S), prev_states (J,41,S), dt_s 두 프레임 시각 차 → EC (K,J) float(1/0) 와 RMS (K,J,4)."""
    if not 0 < dt_s < 0.55:
        raise ValueError(f"EC 간격 {dt_s} — 공식 0 < dt < 0.55 위반")
    o = round(dt_s / INTERVAL)
    fc, fp = _features(cur_states, o, True), _features(prev_states, o, False)
    rms = np.stack([np.sqrt(np.mean((fc[k][:, None] - fp[k][None]) ** 2, -1)) for k in TH], -1)
    ok = np.all(rms <= np.array([TH[k] for k in TH]), -1)
    return ok.astype(np.float64), rms


def check_pair_ec(cur_states, prev_states, dt_s):
    """grpo_scorer._two_frame_ec(공식 규칙 재현, GRPO 보상에서 사용)과 모든 열 j 가 같은지 단언."""
    sys.path.insert(0, os.path.join(HERE, ".."))
    import grpo_scorer as GS
    E, _ = pair_ec_matrix(cur_states, prev_states, dt_s)
    for j in range(prev_states.shape[0]):
        ref = GS._two_frame_ec(cur_states, prev_states[j], dt_s, INTERVAL)
        if not np.array_equal(ref, E[:, j]):
            raise RuntimeError(f"쌍 EC 열 {j} 가 grpo_scorer._two_frame_ec 와 다르다")
    return E


# ------------------------------------------------------------------ 자료
def load_split(dump_dir, chains_npz, split, allow_partial=False, ego_npz=None):
    """dump(modes.npz + score/scores.npz) 와 chains.npz 를 token 으로 맞춘다. 사슬 순서(사슬 번호, 시각)로 재정렬한 dict 를 돌려준다."""
    d = C.load_dir(dump_dir)
    s = np.load(os.path.join(dump_dir, "score", "scores.npz"))
    m = np.load(os.path.join(dump_dir, "modes.npz"))
    if not np.array_equal(s["tokens"].astype(str), d["tokens"]):
        raise RuntimeError("scores/modes token 불일치")
    ch = np.load(chains_npz)
    ci = {t: i for i, t in enumerate(ch["tokens"].astype(str))}
    idx = np.array([ci[t] for t in d["tokens"]])
    if not (ch["split"][idx] == split).all():
        raise RuntimeError(f"덤프에 {split} 아닌 token")
    want = set(ch["tokens"][ch["split"] == split].astype(str))
    if not allow_partial and set(d["tokens"]) != want:
        raise RuntimeError(f"{split}: 덤프 token {len(d['tokens'])} ≠ 사슬 목록 {len(want)}")
    order = np.lexsort((ch["ts_us"][idx], ch["chain"][idx]))
    out = {k: v[order] for k, v in d.items()}
    out["states"] = s["states16"][order]
    out["start"] = s["start_time_s"][order]
    out["log"] = s["log_name"][order].astype(str)
    out["ego"] = s["ego"][order]
    out["poses"] = m["poses16"][order].astype(np.float64)
    if ego_npz is not None:   # 운동학 특징용 자차 값을 모델 입력과 같은 출처(infos: ego2global·ego_status)로 — navtest/navhard 적용과 같은 출처
        ez = np.load(ego_npz)
        ei = {t: k for k, t in enumerate(ez["tokens"].astype(str))}
        ego_i = ez["ego"][[ei[t] for t in out["tokens"]]]
        dd = ego_i - out["ego"]
        dd[:, 2] = (dd[:, 2] + np.pi) % (2 * np.pi) - np.pi
        # 실측(tune 첫 2,500): heading 최대 2.0e-3 rad(infos ego2global 회전행렬 atan2 vs 지표 캐시 사원수 yaw — 출처 표현 차), 나머지 0.
        #   heading 1e-2 rad, 그 밖 1e-3 을 넘으면 출처가 다른 것으로 보고 멈춘다. 최대 차는 out["ego_src_maxdiff"] 로 남긴다.
        lim = np.array([1e-3, 1e-3, 1e-2, 1e-3, 1e-3, 1e-3, 1e-3])
        if (np.abs(dd).max(0) > lim).any():
            raise RuntimeError(f"infos 자차 값이 지표 캐시와 {np.abs(dd).max(0)} 다르다")
        out["ego_src_maxdiff"] = np.abs(dd).max(0)
        out["ego_mc"] = out["ego"]
        out["ego"] = ego_i
    out["chain"] = ch["chain"][idx][order]
    prev_tok = ch["prev"][idx][order].astype(str)
    pos = {t: i for i, t in enumerate(out["tokens"])}
    if allow_partial:   # 스모크 전용: 덤프에 없는 직전 token 은 '없음'으로
        prev_tok = np.array([p if p in pos else "" for p in prev_tok])
    out["prev"] = np.array([pos[p] if p else -1 for p in prev_tok])
    # 사슬 정합: 직전 token 은 같은 로그·같은 사슬, 바로 앞 행, 지표 캐시 시각 차 0 < dt ≤ 0.55(공식 adjacency 규칙)
    for i, p in enumerate(out["prev"]):
        if p < 0:
            continue
        dt = out["start"][i] - out["start"][p]
        if p != i - 1 or out["log"][p] != out["log"][i] or not 0 < dt <= 0.55:
            raise RuntimeError(f"사슬 정합 위반 {out['tokens'][i]}: p={p} dt={dt}")
    # 공식 규칙으로 다시 만든 이웃 관계(로그별 시각 정렬, 직전 token 과 |dt| ≤ 0.55)가 사슬 목록과 같은지
    for lg in np.unique(out["log"]):
        ii = np.where(out["log"] == lg)[0]
        ii = ii[np.argsort(out["start"][ii])]
        for a, b in zip(ii, ii[1:]):
            adj = abs(out["start"][b] - out["start"][a]) <= 0.55
            if adj != (out["prev"][b] == a):
                raise RuntimeError(f"공식 이웃 규칙과 사슬 목록 불일치 {out['tokens'][b]}")
        if out["prev"][ii[0]] >= 0:
            raise RuntimeError("로그 첫 token 에 직전 token")
    return out


def pair_tables(d, check=0):
    """직전 token 이 있는 행 i 마다 EC (16,16) 와 RMS (16,16,4). check>0 이면 앞 check 쌍을 grpo_scorer 와 대조."""
    n = len(d["tokens"])
    EC = np.full((n, 16, 16), np.nan)
    RMS = np.full((n, 16, 16, 4), np.nan)
    k = 0
    for i in range(n):
        p = d["prev"][i]
        if p < 0:
            continue
        dt = d["start"][i] - d["start"][p]
        if k < check:
            check_pair_ec(d["states"][i], d["states"][p], dt)
        EC[i], RMS[i] = pair_ec_matrix(d["states"][i], d["states"][p], dt)
        k += 1
    return EC, RMS


def token_epdms(d, i, m, ec):
    s = d["sub"][i, m]
    mp = s[0] * s[1] * s[2] * s[3]
    if np.isnan(ec):
        return mp * (5 * s[4] + 5 * s[5] + 2 * s[6] + 2 * s[7]) / 14.0
    return mp * (5 * s[4] + 5 * s[5] + 2 * s[6] + 2 * s[7] + 2 * ec) / 16.0


def all_epdms(d):
    """(n,16) EC 없는 EPDMS(/14 식)와 EC 가 1 일 때·0 일 때의 /16 식."""
    s = d["sub"]
    mp = s[..., 0] * s[..., 1] * s[..., 2] * s[..., 3]
    w = 5 * s[..., 4] + 5 * s[..., 5] + 2 * s[..., 6] + 2 * s[..., 7]
    return mp * w / 14.0, mp * (w + 2) / 16.0, mp * w / 16.0


# ------------------------------------------------------------------ 안전 필터(규칙 A) 위험
def safety_risk(d, heads_pt):
    import torch
    ck = torch.load(heads_pt, map_location="cpu", weights_only=True)
    model = C.SafetyHeads(n_extra=int(ck.get("n_extra", 0)))
    model.load_state_dict(ck["state_dict"])
    z = C.predict_logits(model, d)
    T = np.array([ck["temperatures"][h] for h in C.HEADS])
    p = 1 / (1 + np.exp(-z / T))
    return RU.risk(p), p


def rule_a_one(risk_i, resc_i, veto_i, top, tau, delta, score_i):
    """규칙 A 한 token: top 의 위험 < τ 면 top, 아니면 {¬veto ∧ risk ≤ risk_top − δ} 중 score 최대(비면 top)."""
    rt = risk_i[top]
    if rt < tau:
        return top
    Cm = ~veto_i & (risk_i <= rt - delta)
    if not Cm.any():
        return top
    return int(np.argmax(np.where(Cm, score_i, -np.inf)))


def sequential_select(d, risk, rule, pen_fn, lam, mode="pen_then_A"):
    """인과 순차 선택. pen_fn(i, j_prev) → (16,) 벌점(직전 없음이면 호출 안 함). lam = 0 이면 기존 규칙 A 와 같다(단언은 호출자).
    mode:
      pen_then_A : score' = resc − λ·pen; top' = argmax_{¬veto} score'; 그 뒤 규칙 A(대안 점수도 score').
      A_then_pen : 규칙 A 가 고른 s 의 위험 r_s 기준으로 {¬veto ∧ risk ≤ max(r_s, τ 미만이면 τ 미만 유지)} 안에서 score' 최대 — 위험이 커지지 않는 교체만.
    """
    tau, delta = rule["params"]["tau"], rule["params"]["delta"]
    n = len(d["tokens"])
    pick = np.zeros(n, int)
    for i in range(n):
        resc, veto, r = d["resc"][i], d["veto"][i], risk[i]
        p = d["prev"][i]
        if p < 0 or lam == 0:
            score = resc
        else:
            score = resc - lam * pen_fn(i, pick[p])
        if mode == "pen_then_A":
            top = int(np.argmax(np.where(~veto, score, -np.inf))) if (~veto).any() else int(d["sel"][i])
            if p < 0 or lam == 0:
                top = int(d["sel"][i])
            pick[i] = rule_a_one(r, resc, veto, top, tau, delta, score)
        elif mode == "A_then_pen":
            s = rule_a_one(r, resc, veto, int(d["sel"][i]), tau, delta, resc)
            if p < 0 or lam == 0:
                pick[i] = s
                continue
            # 수정(2026-11-23): tune 1차에서 λ→0 인데도 교체 1.5 %·ΔEPDMS −0.05 → 원인: 규칙 A 가 교체한 token 에서 후보 집합을 'risk < τ' 로
            #   넓혀, 규칙 A 가 δ 조건으로 거부한 모드(rescore 더 높음)를 고르게 됨. 규칙 A 가 받아들이는 집합으로만 제한한다:
            #   top 위험 < τ → {¬veto ∧ risk < τ}(규칙 A 가 그대로 둘 모드), A 가 교체 → A 의 후보 집합 {¬veto ∧ risk ≤ r_top − δ}, 교체 불가 → {s}.
            #   #이전 cap = r[s] if r[s] >= tau else tau; Cm = ~veto & (r <= max(cap, r[s])); if r[s] < tau: Cm &= r < tau
            top0 = int(d["sel"][i])
            if r[top0] < tau:
                Cm = ~veto & (r < tau)
            elif s != top0:
                Cm = ~veto & (r <= r[top0] - delta)
            else:
                Cm = np.zeros(16, bool)
            Cm[s] = True
            pick[i] = int(np.argmax(np.where(Cm, score, -np.inf)))
        else:
            raise ValueError(mode)
    return pick


def evaluate(d, pick, EC):
    n = len(pick)
    ar = np.arange(n)
    ec = np.full(n, np.nan)
    for i in range(n):
        p = d["prev"][i]
        if p >= 0:
            ec[i] = EC[i, pick[i], pick[p]]
    e = np.array([token_epdms(d, i, pick[i], ec[i]) for i in range(n)])
    out = dict(epdms=float(e.mean() * 100), ec=float(np.nanmean(ec) * 100), n_ec=int(np.isfinite(ec).sum()))
    for j, k in enumerate(SUB):
        out[k] = float(d["sub"][ar, pick, j].mean() * 100)
    return out, e, ec


def cluster_boot(a, b, groups, n=10000, seed=0):
    """로그 단위 짝지은 부트스트랩: (b − a) 평균의 95 % 구간·0 이하 비율. 표본 = token, 묶음 = 로그."""
    r = np.random.default_rng(seed)
    g = np.unique(groups, return_inverse=True)[1]
    G = g.max() + 1
    sd = np.bincount(g, b - a, G)
    sn = np.bincount(g, None, G)
    m = np.empty(n)
    for k in range(n):
        w = np.bincount(r.integers(0, G, G), minlength=G)
        m[k] = (w * sd).sum() / (w * sn).sum()
    return dict(mean=float((b - a).mean() * 100), ci=[float(np.percentile(m, 2.5) * 100), float(np.percentile(m, 97.5) * 100)],
                frac_le0=float((m <= 0).mean()))


# ------------------------------------------------------------------ 배포 가능한 운동학 쌍 특징(모델 출력 + 자차 속도·가속도·자세만)
def _profiles(P):
    """P (..., 8, 3) ego 프레임 경유점(+heading) → 원점 포함 구간 속도 v (…,8), 가속도 a (…,7), 요 각속도 w (…,8), 요 각가속도 (…,7)."""
    z = np.zeros(P.shape[:-2] + (1, 3))
    Q = np.concatenate([z, P], -2)
    dxy = np.diff(Q[..., :2], axis=-2)
    v = np.linalg.norm(dxy, axis=-1) / 0.5
    dh = (np.diff(Q[..., 2], axis=-1) + np.pi) % (2 * np.pi) - np.pi
    w = dh / 0.5
    return v, np.diff(v, axis=-1) / 0.5, w, np.diff(w, axis=-1) / 0.5


def to_cur_frame(P_prev, ego_prev, ego_cur):
    """직전 프레임 ego 좌표 경유점 → 현재 프레임 ego 좌표(자차 후륜축 전역 자세 = 주행 거리계)."""
    xp, yp, hp = ego_prev[:3]
    xc, yc, hc = ego_cur[:3]
    gx = xp + np.cos(hp) * P_prev[..., 0] - np.sin(hp) * P_prev[..., 1]
    gy = yp + np.sin(hp) * P_prev[..., 0] + np.cos(hp) * P_prev[..., 1]
    dx, dy = gx - xc, gy - yc
    x = np.cos(hc) * dx + np.sin(hc) * dy
    y = -np.sin(hc) * dx + np.cos(hc) * dy
    h = (P_prev[..., 2] + hp - hc + np.pi) % (2 * np.pi) - np.pi
    return np.stack([x, y, h], -1)


N_KIN = 12
KIN_NAMES = ["rms_dv", "rms_da", "rms_dw", "rms_dwd", "max_da", "max_dw", "pos_rms", "pos_end", "v0_cur_minus_ego", "v0_prev_minus_ego",
             "ego_speed", "ego_acc"]


def kin_features(d, i, j_prev):
    """현재 token i 의 16 후보 × 직전 token 선택 후보 j_prev → (16, N_KIN). 시각 맞춤: 현재 구간 k(0..6) ↔ 직전 구간 k+1."""
    p = d["prev"][i]
    Pc = d["poses"][i]                     # (16,8,3)
    Pp = d["poses"][p, j_prev]             # (8,3)
    vc, ac, wc, wdc = _profiles(Pc)
    vp, ap, wp, wdp = _profiles(Pp[None])
    dv = vc[:, :7] - vp[:, 1:8]
    da = ac[:, :6] - ap[:, 1:7]
    dw = wc[:, :7] - wp[:, 1:8]
    dwd = wdc[:, :6] - wdp[:, 1:7]
    Pp_c = to_cur_frame(Pp[1:8], d["ego"][p], d["ego"][i])   # 직전 경유점 2..8 → 현재 프레임 시각 0.5..3.5 s
    dp = np.linalg.norm(Pc[:, :7, :2] - Pp_c[None, :, :2], axis=-1)
    ev = float(np.hypot(*d["ego"][i, 3:5]))
    ea = float(np.hypot(*d["ego"][i, 5:7]))
    f = np.stack([np.sqrt((dv ** 2).mean(1)), np.sqrt((da ** 2).mean(1)), np.sqrt((dw ** 2).mean(1)), np.sqrt((dwd ** 2).mean(1)),
                  np.abs(da).max(1), np.abs(dw).max(1), np.sqrt((dp ** 2).mean(1)), dp[:, -1],
                  vc[:, 0] - ev, np.full(16, vp[0, 1] - ev), np.full(16, ev), np.full(16, ea)], -1)
    return f
