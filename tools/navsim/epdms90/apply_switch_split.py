# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — 교체 판정기의 navtest·navhard 적용. 선택·튜닝 없음(설정·모델은 navtrain tune 에서 고정).
# 기존 소스 무수정.
"""입력: 안전 필터 적용 덤프 modes.npz(기준 pkl 과 비트 일치 검증 끝), 그 시드의 안전 헤드·규칙, EC 선택 chosen.json·learned_head.pkl,
  교체 판정기 switch_s{seed}.pkl(+ chosen_switch.json), 기존 EC 선택 적용 결과(full_s{s}[_navhard]_safetyfilter_ec/picks.npz, navsim_pred.pkl).
처리(인과 순차, 직전 관계는 apply_ec_split 과 같은 공식 규칙): token 마다 c = 규칙 A + EC 벌점 선택(기존과 같은 식) → ĝ(m) 예측 →
  max ĝ > θ 이면 교체. 직전 선택은 '이 규칙이 실제로 고른' 후보.
단언: (1) 교체를 끈 순차 선택이 기존 EC 선택 적용 결과(picks.npz new)와 token 마다 같다(같은 덤프·헤드·규칙·벌점 모델).
      (2) 새 선택 = 기존 EC 선택인 token 은 그 pred 와 비트 동일, = 원 선택이면 기준 pred 와 비트 동일.
      (3) 교체 대상은 거부(−999) 후보가 아니다. restrict=riskcap 이면 위험 ≤ max(위험_c, τ).
산출(--out-dir): navsim_pred.pkl, picks.npz(new, ec(교체 전), safetyfilter, sel, prev), apply_stats.json.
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
sys.path.insert(0, os.path.join(HERE, "..", "ec_consistency"))
import apply_ec_split as AE  # noqa: E402
import switch_lib as SL  # noqa: E402
from switch_lib import C, E  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for k in ("modes-dir", "ref-pred", "ec-dir", "heads", "rule-json", "ec-chosen", "ec-learned", "switch", "switch-chosen", "infos", "out-dir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--mapping", choices=["navtest", "navhard"], required=True)
    a = ap.parse_args()
    if os.path.exists(a.out_dir) and os.listdir(a.out_dir):
        raise SystemExit(f"{a.out_dir} 가 비어 있지 않다")
    ver = json.load(open(os.path.join(a.modes_dir, "verify.json")))
    if not ver["all_bit_identical"] or os.path.abspath(a.ref_pred) != ver["ref_pred"]:
        raise SystemExit("덤프 검증 실패 또는 --ref-pred 불일치")
    # 아래 pkl 은 모두 이 프로젝트 체인이 만든 신뢰 출처 파일(공식 pred 사전, sklearn 모델)이다.
    ref = pickle.load(open(a.ref_pred, "rb"))
    ecp = pickle.load(open(os.path.join(a.ec_dir, "navsim_pred.pkl"), "rb"))
    ecpk = np.load(os.path.join(a.ec_dir, "picks.npz"))
    d = C.load_modes_only(a.modes_dir)
    d["cmd"] = np.load(os.path.join(a.modes_dir, "modes.npz"))["cmd"]
    toks = [str(t) for t in d["tokens"]]
    if set(toks) != set(ref) or set(toks) != set(ecp):
        raise SystemExit("token 집합이 기준/EC pred 와 다르다")
    rec = AE.infos_table(a.infos)
    prev = AE.prev_navtest(toks, rec) if a.mapping == "navtest" else AE.prev_navhard(toks)
    order = AE.topo(toks, prev)
    D = {k: v[order] for k, v in d.items()}
    D["tokens"] = np.array(toks)[order]
    D["poses"] = D["poses16"].astype(np.float64)
    D["ego"] = np.stack([rec[t][0] for t in D["tokens"]])
    pos = {t: i for i, t in enumerate(D["tokens"])}
    D["prev"] = np.array([pos[prev[t]] if t in prev else -1 for t in D["tokens"]])
    assert all(p < i for i, p in enumerate(D["prev"]))
    risk, p = E.safety_risk(D, a.heads)
    rule = json.load(open(a.rule_json))
    ch = json.load(open(a.ec_chosen))
    if ch["mode"] != "A_then_pen" or ch["pen"] != "learned" or rule.get("rule", "A") != "A":
        raise SystemExit("허용 안 되는 EC 설정")
    lh = pickle.load(open(a.ec_learned, "rb"))
    if lh["features"] != E.KIN_NAMES:
        raise RuntimeError("EC 벌점 특징 이름 불일치")
    F = SL.kin_all(D)
    pen = SL.ec_pen_table(lh["model"], F)
    sw = pickle.load(open(a.switch, "rb"))
    sc = json.load(open(a.switch_chosen))
    groups, theta, restrict = tuple(sc["groups"]), float(sc["theta"]), sc["restrict"]
    if tuple(sw["groups"]) != groups:
        raise RuntimeError("판정기 특징 묶음이 chosen 과 다르다")
    # (1) 교체를 끈 순차 선택 = 기존 EC 선택 적용 결과
    base_ec = SL.run_sequential(D, risk, p, rule, pen, ch["lam"])
    epos = {t: i for i, t in enumerate(ecpk["tokens"].astype(str))}
    ref_ec = np.array([ecpk["new"][epos[t]] for t in D["tokens"]])
    if not np.array_equal(base_ec, ref_ec):
        raise RuntimeError(f"교체 없는 순차 선택이 기존 EC 선택과 {(base_ec != ref_ec).sum()} token 다르다")
    new, cc = SL.run_sequential(D, risk, p, rule, pen, ch["lam"], switch=sw["model"], theta=theta, pca=sw["pca"], groups=groups,
                                restrict=None if restrict == "none" else restrict, return_c=True)
    tau = rule["params"]["tau"]
    for i in range(len(new)):
        m = int(new[i])
        if m == cc[i]:
            continue
        if D["veto"][i][m]:
            raise RuntimeError(f"{D['tokens'][i]}: 거부 후보로 교체")
        if restrict == "riskcap" and risk[i][m] > max(risk[i][cc[i]], tau) + 1e-12:
            raise RuntimeError(f"{D['tokens'][i]}: 위험 상한 위반")
    out = {}
    for i, t in enumerate(D["tokens"]):
        v = np.asarray(D["poses16"][i, new[i]], np.float32)
        if new[i] == ref_ec[i] and not np.array_equal(v, np.asarray(ecp[t])):
            raise RuntimeError(f"{t}: EC 선택과 같은 후보인데 EC pred 와 다르다")
        if new[i] == D["sel"][i] and not np.array_equal(v, np.asarray(ref[t])):
            raise RuntimeError(f"{t}: 원 선택인데 기준 pred 와 다르다")
        out[str(t)] = v
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "navsim_pred.pkl.tmp"), "wb") as f:
        pickle.dump(out, f)
    os.replace(os.path.join(a.out_dir, "navsim_pred.pkl.tmp"), os.path.join(a.out_dir, "navsim_pred.pkl"))
    sf = np.array([ecpk["safetyfilter"][epos[t]] for t in D["tokens"]])
    np.savez(os.path.join(a.out_dir, "picks.npz"), tokens=D["tokens"].astype("U64"), new=new, ec=ref_ec, c=cc, safetyfilter=sf, sel=D["sel"],
             prev=np.array([D["tokens"][q] if q >= 0 else "" for q in D["prev"]], "U64"))
    rows = D["prev"] >= 0
    st = dict(n=len(new), n_with_prev=int(rows.sum()), switch_vs_ec=float((new != ref_ec).mean()), switch_vs_c=float((new != cc).mean()),
              switch_vs_safetyfilter=float((new != sf).mean()), override_vs_original=float((new != D["sel"]).mean()),
              switch_chosen=sc, ec_chosen=dict(pen=ch["pen"], mode=ch["mode"], lam=ch["lam"]), rule=rule, heads=os.path.abspath(a.heads),
              switch_model=os.path.abspath(a.switch), mapping=a.mapping, modes_dir=os.path.abspath(a.modes_dir), ref_pred=os.path.abspath(a.ref_pred),
              ec_dir=os.path.abspath(a.ec_dir), tool="tools/navsim/epdms90/apply_switch_split.py", finished=time.strftime("%F %T"))
    json.dump(st, open(os.path.join(a.out_dir, "apply_stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in st.items() if k not in ("rule",)}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
