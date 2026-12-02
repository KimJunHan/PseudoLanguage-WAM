# 신규(2026-11-23): EC 일관성 선택의 navtest·navhard 적용 — 신규 파일(기존 소스 무수정). 선택·튜닝 없음(λ·모드·벌점 모델은 navtrain tune 에서 고정).
"""dump_eval_split.py 의 modes.npz(기준 pkl 과 비트 일치 검증 끝) + 그 시드의 안전 헤드·rule_chosen.json + ec_select.py 의 chosen.json·learned_head.pkl
→ 새 navsim_pred.pkl. 직전 token 관계(공식 규칙):
  navtest : run_pdm_score_one_stage.infer_start_adjacent_mapping — 로그별 시각 정렬, 직전 평가 token 과 |Δt| ≤ 0.55 s (infos timestamp 사용).
  navhard : navhard_two_stage.yaml reactive_all_mapping 의 (orig, prev) 와 2단계 (now, prev) 쌍.
인과: 직전 token 을 먼저 처리하고(위상 순서) 그 token 에서 **이 규칙이 고른** 후보를 기준으로 현재 token 의 벌점을 매긴다.
단언: λ = 0 결과가 apply_split.py 규칙 A 와 같음, 새 선택 = 규칙 A 선택인 token 은 기존 안전 필터 pred(--filter-pred)와 비트 동일.
사용: python tools/navsim/ec_consistency/apply_ec_split.py --modes-dir <dump> --ref-pred <기준 pkl> --filter-pred <안전 필터 pkl> \
    --heads <heads.pt> --rule-json <rule> --chosen <chosen.json> --learned <learned_head.pkl> --infos <infos pkl> --mapping navtest|navhard --out-dir <new>
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "safety_scorer"))
import common as C  # noqa: E402
import ec_lib as E  # noqa: E402
import rules as RU  # noqa: E402

NAVHARD_YAML = "/home1/irteam/data-vol1/src/navsim_ref/navsim/planning/script/config/common/train_test_split/navhard_two_stage.yaml"


def infos_table(path):
    infos = pickle.load(open(path, "rb"))["infos"]   # 체인이 만든 신뢰 출처 파일
    rec = {}
    for x in infos:
        t = x.get("navsim_token")
        if x.get("is_eval_frame") and t is not None:
            assert t not in rec, f"infos 에 token {t} 중복"   # 수정(2026-11-23, 검토 A 권장): 조용한 덮어쓰기 방지
            T = np.asarray(x["ego2global"], np.float64)
            es = np.asarray(x["ego_status"], np.float64).reshape(-1)
            rec[t] = (np.array([T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0]), es[0], es[1], es[2], es[3]]), x.get("log_name"),
                      int(x["timestamp"]))
    return rec


def prev_navtest(tokens, rec):
    by = {}
    for t in tokens:
        by.setdefault(rec[t][1], []).append((rec[t][2], t))
    prev = {}
    for v in by.values():
        v.sort()
        for (ta, a), (tb, b) in zip(v, v[1:]):
            if abs(tb - ta) / 1e6 <= 0.55:
                prev[b] = a
    return prev


def prev_navhard(tokens):
    import yaml
    mp = yaml.safe_load(open(NAVHARD_YAML))["reactive_all_mapping"]
    prev = {}
    S = set(tokens)
    for orig, pv, pairs in mp:
        for now, p in [(orig, pv)] + [tuple(x) for x in pairs]:
            if now in S and p in S:
                if now in prev and prev[now] != p:
                    raise RuntimeError(f"{now}: 직전 token 이 둘 이상")
                prev[now] = p
    return prev


def topo(tokens, prev):
    pos = {t: i for i, t in enumerate(tokens)}
    order, seen = [], set()
    for t in tokens:
        stack = []
        u = t
        while u not in seen:
            stack.append(u)
            u = prev.get(u)
            if u is None:
                break
            if u in stack:
                raise RuntimeError("직전 관계에 순환")
        for u in reversed(stack):
            seen.add(u); order.append(pos[u])
    return np.array(order)


def main():
    ap = argparse.ArgumentParser()
    for k in ("modes-dir", "ref-pred", "filter-pred", "heads", "rule-json", "chosen", "infos", "out-dir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--learned", default=None)
    ap.add_argument("--mapping", choices=["navtest", "navhard"], required=True)
    a = ap.parse_args()
    if os.path.exists(a.out_dir) and os.listdir(a.out_dir):
        raise SystemExit(f"{a.out_dir} 가 비어 있지 않다")
    ver = json.load(open(os.path.join(a.modes_dir, "verify.json")))
    if not ver["all_bit_identical"] or os.path.abspath(a.ref_pred) != ver["ref_pred"]:
        raise SystemExit("덤프 검증 실패 또는 --ref-pred 불일치")
    ref = pickle.load(open(a.ref_pred, "rb"))
    filt = pickle.load(open(a.filter_pred, "rb"))
    d = C.load_modes_only(a.modes_dir)
    toks = [str(t) for t in d["tokens"]]
    if set(toks) != set(ref) or set(toks) != set(filt):
        raise SystemExit("token 집합이 기준/필터 pred 와 다르다")
    rec = infos_table(a.infos)
    prev = prev_navtest(toks, rec) if a.mapping == "navtest" else prev_navhard(toks)
    order = topo(toks, prev)
    D = {k: v[order] for k, v in d.items()}
    D["tokens"] = np.array(toks)[order]
    D["poses"] = D["poses16"].astype(np.float64)
    D["ego"] = np.stack([rec[t][0] for t in D["tokens"]])
    pos = {t: i for i, t in enumerate(D["tokens"])}
    D["prev"] = np.array([pos[prev[t]] if t in prev else -1 for t in D["tokens"]])
    assert all(p < i for i, p in enumerate(D["prev"]))
    risk, p = E.safety_risk(D, a.heads)
    rule = json.load(open(a.rule_json))
    ch = json.load(open(a.chosen))
    # 수정(2026-11-23, 검토 A 권장 1): 규칙 A 허용 집합 보장이 성립하는 조합만 허용
    if ch["mode"] != "A_then_pen" or rule.get("rule", "A") != "A":
        raise SystemExit(f"허용 안 되는 조합: mode={ch['mode']} rule={rule.get('rule')}")
    base = E.sequential_select(D, risk, rule, None, 0.0)
    if not np.array_equal(base, RU.apply("A", rule["params"], p, D["resc"], D["veto"], D["sel"], D["L"])):
        raise RuntimeError("λ=0 이 규칙 A 와 다르다")
    rows = np.where(D["prev"] >= 0)[0]
    F = np.full((len(D["tokens"]), 16, 16, E.N_KIN), np.nan, np.float32)
    for i in rows:
        for j in range(16):
            F[i, j] = E.kin_features(D, i, j)
    tab = np.full(F.shape[:3], np.nan)
    if ch["pen"] == "learned":
        lh = pickle.load(open(a.learned, "rb"))   # ec_select.py 가 만든 신뢰 출처 파일(sklearn 모델)
        if lh["features"] != E.KIN_NAMES:
            raise RuntimeError("특징 이름 불일치")
        tab[rows] = lh["model"].predict_proba(F[rows].reshape(-1, E.N_KIN))[:, 1].reshape(len(rows), 16, 16)
    elif ch["pen"] == "kin_raw":
        tab[rows] = F[rows][..., 1] / 0.7 + F[rows][..., 2] / 0.1
    else:
        raise SystemExit(f"배포 불가 벌점 {ch['pen']}")
    new = E.sequential_select(D, risk, rule, lambda i, j: tab[i, j], ch["lam"], ch["mode"])
    # 수정(2026-11-23, 검토 A 권장 1): token 마다 새 선택이 규칙 A 허용 집합 안인지 독립적으로 단언
    tau, delta = rule["params"]["tau"], rule["params"]["delta"]
    for i in range(len(new)):
        m, b, t0, r = int(new[i]), int(base[i]), int(D["sel"][i]), risk[i]
        if m == b:
            continue
        ok = (not D["veto"][i][m]) and ((r[m] < tau) if r[t0] < tau else (b != t0 and r[m] <= r[t0] - delta))
        if not ok:
            raise RuntimeError(f"{D['tokens'][i]}: 새 선택 {m} 이 규칙 A 허용 집합 밖")
    pen_base = [float(tab[i, base[i], base[D['prev'][i]]]) for i in rows]
    out = {}
    for i, t in enumerate(D["tokens"]):
        v = np.asarray(D["poses16"][i, new[i]], np.float32)
        if new[i] == base[i] and not np.array_equal(v, np.asarray(filt[t])):
            raise RuntimeError(f"{t}: 규칙 A 와 같은 선택인데 안전 필터 pred 와 다르다")
        if new[i] == D["sel"][i] and not np.array_equal(v, np.asarray(ref[t])):
            raise RuntimeError(f"{t}: 원 선택인데 기준 pred 와 다르다")
        out[str(t)] = v
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "navsim_pred.pkl.tmp"), "wb") as f:
        pickle.dump(out, f)
    os.replace(os.path.join(a.out_dir, "navsim_pred.pkl.tmp"), os.path.join(a.out_dir, "navsim_pred.pkl"))
    np.savez(os.path.join(a.out_dir, "picks.npz"), tokens=D["tokens"].astype("U64"), new=new, safetyfilter=base, sel=D["sel"],
             prev=np.array([D["tokens"][q] if q >= 0 else "" for q in D["prev"]], "U64"))
    st = dict(n=len(new), n_with_prev=int(len(rows)), switch_vs_safetyfilter=float((new != base).mean()),
              switch_vs_safetyfilter_with_prev=float((new != base)[rows].mean()) if len(rows) else None,
              override_vs_original=float((new != D["sel"]).mean()), safetyfilter_override=float((base != D["sel"]).mean()),
              pen_mean_safetyfilter_pairs=float(np.mean(pen_base)) if len(rows) else None,
              pen_mean_new_pairs=float(np.mean([tab[i, new[i], new[D['prev'][i]]] for i in rows])) if len(rows) else None,
              chosen=ch, rule=rule, heads=os.path.abspath(a.heads), mapping=a.mapping, modes_dir=os.path.abspath(a.modes_dir),
              ref_pred=os.path.abspath(a.ref_pred), filter_pred=os.path.abspath(a.filter_pred), tool="tools/navsim/ec_consistency/apply_ec_split.py",
              finished=time.strftime("%F %T"))
    json.dump(st, open(os.path.join(a.out_dir, "apply_stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
