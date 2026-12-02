# 신규(2026-11-23): EC 일관성 선택 — navtrain tune 분할에서 설계·λ 선택, held 분할에서 1회 측정. 기존 소스 무수정. CPU 전용(navsim env).
"""입력: tune/held 덤프(dump_chain_windows.py + score_chain_states.py), chains.npz, 시드 0 안전 헤드·규칙(rule_chosen.json).
기준 = 현재 최종 선택(안전 필터 규칙 A, τ 0.2·δ 0.1). 새 선택 = 인과 순차 규칙(ec_lib.sequential_select):
  직전 token 에서 **이 규칙이 고른** 후보 j 에 대한 EC 실패 벌점 pen(m, j) 로 score' = rescore − λ·pen, 그 뒤(또는 앞) 규칙 A.
벌점 종류:
  learned : 배포 가능 — 운동학 쌍 특징(ec_lib.kin_features: 모델 경유점·자차 속도/가속도·주행 거리계 자세)로 학습한 EC 실패 확률
            (HistGradientBoosting, tune 분할만으로 학습; λ 고를 때는 tune 안 로그 2 겹 교차 적합 예측 사용).
  kin_raw : 배포 가능, 학습 없음 — rms_da/0.7 + rms_dw/0.1 (공식 문턱으로 정규화한 경유점 가속도·요 각속도 차).
  sim     : 참고(배포 불가 가능성) — 지표 캐시 자차 상태로 PDM 시뮬레이션한 정확 EC 실패(1 − EC). 조향각 등 AgentInput 밖 상태 사용.
λ·모드는 tune 분할 EPDMS 최대로만 고른다(held·navtest·navhard 미사용). held 는 고른 설정 하나 + 기준 + 상한(oracle)만 1회 계산.
산출(--out): tables_{tune,held}.npz(쌍 EC 표), tune_grid.json, chosen.json, held_eval.json, learned_head.pkl, log(stdout).
사용: source scripts/navsim/navsim_env.sh && $NAVSIM_PY tools/navsim/ec_consistency/ec_select.py --root results/navsim_ec_consistency_20261123 \
      --heads-dir results/navsim_safety_scorer_safe_20261117 --out results/navsim_ec_consistency_20261123/select_s0
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ec_lib as E  # noqa: E402

LAMS = [0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]  # 수정(2026-11-23): tune 1차에서 learned·sim 최선이 격자 끝(0.5) → 1·2·5, 2차에서 5 가 끝 → 10·20 추가(held 평가 전)
MODES = ["pen_then_A", "A_then_pen"]


def tables(d, path, check):
    if os.path.exists(path):
        z = np.load(path)
        if np.array_equal(z["tokens"], d["tokens"]):
            return z["EC"], z["RMS"]
    EC, RMS = E.pair_tables(d, check=check)
    np.savez(path, tokens=d["tokens"], EC=EC, RMS=RMS)
    return EC, RMS


def kin_all(d):
    """(n,16 j,16 m,N_KIN) — 직전 token 의 모든 후보 j 에 대해(순차 선택이 어떤 j 를 고르든 조회 가능)."""
    n = len(d["tokens"])
    F = np.full((n, 16, 16, E.N_KIN), np.nan, np.float32)
    for i in range(n):
        if d["prev"][i] >= 0:
            for j in range(16):
                F[i, j] = E.kin_features(d, i, j)
    return F


def train_rows(d, F, EC, base, ii, rng):
    """학습 행: 직전 token 이 있는 행 i ∈ ii, j ∈ {기준 선택, 무작위 다른 비거부 후보 1 개}, 현재 후보 m 16 개 전부. 라벨 = EC 실패."""
    X, y = [], []
    for i in ii:
        p = d["prev"][i]
        js = [base[p]]
        others = [j for j in np.where(~d["veto"][p])[0] if j != base[p]]
        if others:
            js.append(int(rng.choice(others)))
        for j in js:
            X.append(F[i, j]); y.append(1.0 - EC[i, :, j])
    return np.concatenate(X), np.concatenate(y)


def fit(X, y):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0)
    m.fit(X, y.astype(int))
    return m


def predict_all(model, F, rows):
    P = np.full(F.shape[:3], np.nan)
    if len(rows):
        P[rows] = model.predict_proba(F[rows].reshape(-1, E.N_KIN))[:, 1].reshape(len(rows), 16, 16)
    return P   # (n, j, m)


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


def run_rule(d, risk, rule, pen_tab, lam, mode):
    """pen_tab (n, 16 j, 16 m)."""
    return E.sequential_select(d, risk, rule, lambda i, j: pen_tab[i, j], lam, mode)


def oracle_greedy(d, EC):
    """상한: 사슬 순으로 실제 token EPDMS(EC 포함) 최대 후보를 고름(직전 선택 고정, 거부 후보 포함 16 개 중)."""
    n = len(d["tokens"])
    pick = np.zeros(n, int)
    e14, e1, e0 = E.all_epdms(d)
    for i in range(n):
        p = d["prev"][i]
        if p < 0:
            pick[i] = int(np.argmax(e14[i]))
        else:
            ec = EC[i, :, pick[p]]
            pick[i] = int(np.argmax(np.where(ec > 0.5, e1[i], e0[i])))
    return pick


def summarize(d, EC, pick, base, name):
    o, e, ec = E.evaluate(d, pick, EC)
    o["switch_vs_base"] = float((pick != base).mean())
    o["name"] = name
    return o, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--heads-dir", required=True)
    ap.add_argument("--rule-json", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tune", default="tune_s0")
    ap.add_argument("--held", default="held_s0")
    ap.add_argument("--smoke", action="store_true", help="smoke_dump 하나를 tune·held 양쪽으로(경로 점검 전용, 수치 무의미)")
    ap.add_argument("--check-pairs", type=int, default=300)
    ap.add_argument("--no-held", action="store_true", help="tune 만(λ 고르기까지)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    ch = os.path.join(a.root, "chains.npz")
    rule = json.load(open(a.rule_json or os.path.join(a.heads_dir, "rule_chosen.json")))
    if rule["rule"] != "A":
        raise SystemExit("규칙 A 만")
    heads = os.path.join(a.heads_dir, "heads_x", "heads.pt")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "safety_scorer"))
    import rules as RU

    def prep(name, split):
        d = E.load_split(os.path.join(a.root, name), ch, split, allow_partial=a.smoke, ego_npz=os.path.join(a.root, "ego_infos_chains.npz"))
        EC, RMS = tables(d, os.path.join(a.out, f"tables_{name}.npz"), a.check_pairs)
        risk, p = E.safety_risk(d, heads)
        base = E.sequential_select(d, risk, rule, None, 0.0)
        ref = RU.apply("A", rule["params"], p, d["resc"], d["veto"], d["sel"], d["L"])
        if not np.array_equal(base, ref):
            raise RuntimeError(f"{split}: λ=0 순차 선택이 규칙 A(apply_split 과 같은 함수)와 다르다")
        F = kin_all(d)
        rows = np.where(d["prev"] >= 0)[0]
        print(f"[{split}] token {len(d['tokens'])}, 직전 있음 {len(rows)}, 로그 {len(np.unique(d['log']))}, 규칙 A 교체 {(base != d['sel']).mean():.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        return d, EC, risk, base, F, rows

    tu = prep("smoke_dump" if a.smoke else a.tune, "tune")
    d, EC, risk, base, F, rows = tu
    rng = np.random.default_rng(0)
    # 2 겹 교차 적합(로그 단위) — tune 안에서 λ 를 고를 때 학습 표본 내 예측을 쓰지 않는다
    logs = np.unique(d["log"])
    fold_of_log = {lg: int(E_hash(lg) % 2) for lg in logs}
    fold = np.array([fold_of_log[lg] for lg in d["log"]])
    P_cf = np.full(F.shape[:3], np.nan)
    for k in (0, 1):
        tr = rows[fold[rows] != k]
        te = rows[fold[rows] == k]
        X, y = train_rows(d, F, EC, base, tr, rng)
        mdl = fit(X, y)
        P_cf[te] = predict_all(mdl, F, te)[te]
    X, y = train_rows(d, F, EC, base, rows, rng)
    final = fit(X, y)
    with open(os.path.join(a.out, "learned_head.pkl"), "wb") as f:
        pickle.dump(dict(model=final, features=E.KIN_NAMES, trained_on="tune", n_rows=int(len(y)), pos_rate=float(y.mean())), f)
    # 교차 적합 AUC(기준 직전 선택 쌍)
    yb = np.concatenate([1 - EC[i, :, base[d["prev"][i]]] for i in rows])
    sb = np.concatenate([P_cf[i, base[d["prev"][i]]] for i in rows])
    kin_raw = np.full(F.shape[:3], np.nan)
    kin_raw[rows] = F[rows][..., 1] / 0.7 + F[rows][..., 2] / 0.1
    sim_pen = np.full(F.shape[:3], np.nan)
    sim_pen[rows] = 1.0 - np.transpose(EC[rows], (0, 2, 1))          # (n, j, m)
    kr = np.concatenate([kin_raw[i, base[d["prev"][i]]] for i in rows])
    head_rep = dict(cf_auc_learned=auc(yb, sb), auc_kin_raw=auc(yb, kr), ec_fail_rate_base=float(yb.mean()), n_pairs=int(len(rows)))
    print("[tune] EC 실패 예측", json.dumps(head_rep), flush=True)
    pens = dict(learned=P_cf, kin_raw=kin_raw, sim=sim_pen)
    grid = []
    bo, be = summarize(d, EC, base, base, "base")
    for pn, tab in pens.items():
        for mode in MODES:
            for lam in LAMS[1:]:
                lam_ = lam * (10 if pn == "kin_raw" else 1)   # kin_raw 는 값 범위가 커서(대략 0~10) 같은 격자를 ×10
                pk = run_rule(d, risk, rule, tab, lam_, mode)
                o, _ = summarize(d, EC, pk, base, f"{pn}|{mode}|{lam_}")
                o.update(pen=pn, mode=mode, lam=lam_, d_epdms=o["epdms"] - bo["epdms"], d_ec=o["ec"] - bo["ec"], d_ep=o["ep"] - bo["ep"],
                         d_nc=o["nc"] - bo["nc"])
                grid.append(o)
    og, _ = summarize(d, EC, oracle_greedy(d, EC), base, "oracle_greedy")
    tune_rep = dict(base=bo, oracle_greedy=og, head=head_rep, grid=grid,
                    ec_all_one_epdms=float(np.mean([E.token_epdms(d, i, base[i], 1.0 if d["prev"][i] >= 0 else np.nan)
                                                     for i in range(len(base))]) * 100))
    json.dump(tune_rep, open(os.path.join(a.out, "tune_grid.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[tune] 기준 EPDMS {bo['epdms']:.3f} EC {bo['ec']:.2f} | EC 전부 1 {tune_rep['ec_all_one_epdms']:.3f} | 탐욕 상한 {og['epdms']:.3f}", flush=True)
    for pn in pens:
        best = max((g for g in grid if g["pen"] == pn), key=lambda g: g["epdms"])
        print(f"[tune] {pn:8s} 최선 {best['mode']} λ={best['lam']}: ΔEPDMS {best['d_epdms']:+.3f} ΔEC {best['d_ec']:+.2f} ΔEP {best['d_ep']:+.3f} "
              f"ΔNC {best['d_nc']:+.3f} 교체 {best['switch_vs_base']:.3f}", flush=True)
    # 배포 가능한 벌점(learned, kin_raw) 중 tune EPDMS 최대를 고른다(sim 은 참고만)
    cands = [g for g in grid if g["pen"] in ("learned", "kin_raw")]
    ch_ = max(cands, key=lambda g: g["epdms"])
    chosen = dict(pen=ch_["pen"], mode=ch_["mode"], lam=ch_["lam"], tune=ch_, rule=rule, heads=os.path.abspath(heads),
                  selected_on="navtrain tune 분할 EPDMS 최대(배포 가능 벌점 learned·kin_raw 만)", time=time.strftime("%F %T"))
    sim_best = max((g for g in grid if g["pen"] == "sim"), key=lambda g: g["epdms"])
    json.dump(chosen, open(os.path.join(a.out, "chosen.json"), "w"), indent=1, ensure_ascii=False)
    print(f"[선택] {chosen['pen']} {chosen['mode']} λ={chosen['lam']}", flush=True)
    if a.no_held:
        return
    # ---------------- held: 1 회
    d, EC, risk, base, F, rows = prep("smoke_dump" if a.smoke else a.held, "tune" if a.smoke else "held")
    if chosen["pen"] == "learned":
        tab = predict_all(final, F, rows)
    else:
        tab = np.full(F.shape[:3], np.nan); tab[rows] = F[rows][..., 1] / 0.7 + F[rows][..., 2] / 0.1
    pk = run_rule(d, risk, rule, tab, chosen["lam"], chosen["mode"])
    simt = np.full(F.shape[:3], np.nan); simt[rows] = 1.0 - np.transpose(EC[rows], (0, 2, 1))
    pk_sim = run_rule(d, risk, rule, simt, sim_best["lam"], sim_best["mode"])
    bo, be = summarize(d, EC, base, base, "base")
    no, ne = summarize(d, EC, pk, base, "new")
    so, se = summarize(d, EC, pk_sim, base, "sim_ref")
    og, oe = summarize(d, EC, oracle_greedy(d, EC), base, "oracle_greedy")
    yb = np.concatenate([1 - EC[i, :, base[d["prev"][i]]] for i in rows])
    sb = np.concatenate([tab[i, base[d["prev"][i]]] for i in rows])
    # 교체가 도운/해친 비율(token EPDMS 기준)
    ch_mask = pk != base
    rep = dict(base=bo, new=no, sim_reference=dict(**so, lam=sim_best["lam"], mode=sim_best["mode"]), oracle_greedy=og,
               ec_all_one_epdms=float(np.mean([E.token_epdms(d, i, base[i], 1.0 if d["prev"][i] >= 0 else np.nan) for i in range(len(base))]) * 100),
               delta={k: no[k] - bo[k] for k in ("epdms", "ec", "ep", "nc", "dac", "ttc", "lk", "hc", "ddc", "tlc")},
               boot_new_vs_base=E.cluster_boot(be, ne, d["log"]), boot_sim_vs_base=E.cluster_boot(be, se, d["log"]),
               switch_rate=float(ch_mask.mean()), helped=float(((ne > be + 1e-9) & ch_mask).mean()), hurt=float(((ne < be - 1e-9) & ch_mask).mean()),
               auc_pen_on_base_pairs=auc(yb, sb), n_tokens=int(len(base)), n_with_prev=int(len(rows)), n_logs=int(len(np.unique(d["log"]))),
               chosen=chosen, time=time.strftime("%F %T"))
    json.dump(rep, open(os.path.join(a.out, "held_eval.json"), "w"), indent=1, ensure_ascii=False)
    print("[held] " + json.dumps({k: rep[k] for k in ("delta", "boot_new_vs_base", "switch_rate", "helped", "hurt", "auc_pen_on_base_pairs")},
                                 ensure_ascii=False), flush=True)
    print(f"[held] 기준 {bo['epdms']:.3f} → 새 {no['epdms']:.3f} | sim 참고 {so['epdms']:.3f} | EC 전부 1 {rep['ec_all_one_epdms']:.3f} | "
          f"탐욕 상한 {og['epdms']:.3f} ({time.time() - t0:.0f}s)", flush=True)


def E_hash(s):
    import hashlib
    return int.from_bytes(hashlib.sha256(("fold:" + s).encode()).digest()[:8], "big")


if __name__ == "__main__":
    main()
