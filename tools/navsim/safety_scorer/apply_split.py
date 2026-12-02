# 수정(2026-11-17): 안전 판정 필터의 navtest·navhard 적용 2 단계 — 신규 파일(기존 소스 무수정). 선택·튜닝 없음(규칙·헤드는 navtrain 보정 분할에서 이미 고정).
"""dump_eval_split.py 의 modes.npz(기준 pkl 과 비트 일치 검증 끝) + 그 시드의 heads.pt + rule_chosen.json → 새 navsim_pred.pkl.
새 예측 = poses16[rule 선택] (float32 (8,3), 기준 pkl 과 같은 형식·같은 token 집합). 덮어쓰지 않은 token 은 기준 값과 비트 동일함을 단언.
산출(--out-dir, 새 폴더): navsim_pred.pkl, apply_stats.json(덮어쓰기 비율·위험 플래그 비율·헤드/규칙/입력 경로). 채점은 하지 않는다(체인과 같은 채점 스크립트로 따로).
사용: python tools/navsim/safety_scorer/apply_split.py --modes-dir <dump> --ref-pred <navsim_pred.pkl> --heads <heads.pt> --rule-json <rule_chosen.json> --out-dir <new>
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import rules as RU  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes-dir", required=True)
    ap.add_argument("--ref-pred", required=True)
    ap.add_argument("--heads", required=True)
    ap.add_argument("--rule-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--compare-dir", default=None, help="수정(2026-11-17): 검토 6 — 비교용 navtrain 보류 덤프 폴더(같은 헤드·규칙의 위험 분포·플래그·덮어쓰기 비율, 보고 전용)")
    ap.add_argument("--allow-partial", action="store_true", help="스모크(--limit-scenes 덤프) 전용: 기준 token 의 부분집합 허용")
    a = ap.parse_args()
    torch.set_num_threads(8)
    if os.path.exists(a.out_dir) and os.listdir(a.out_dir):
        raise SystemExit(f"{a.out_dir} 가 비어 있지 않다")
    ver = json.load(open(os.path.join(a.modes_dir, "verify.json")))
    if not ver["all_bit_identical"]:
        raise SystemExit("덤프가 기준과 비트 일치 검증을 통과하지 못했다")
    if os.path.abspath(a.ref_pred) != ver["ref_pred"]:
        raise SystemExit("--ref-pred 가 덤프 검증에 쓴 기준과 다르다")
    ref = pickle.load(open(a.ref_pred, "rb"))   # 체인이 직접 만든 파일(신뢰 출처)
    d = C.load_modes_only(a.modes_dir)
    if not a.allow_partial and set(d["tokens"]) != set(ref):
        raise SystemExit("token 집합이 기준과 다르다")
    ck = torch.load(a.heads, map_location="cpu", weights_only=True)
    model = C.SafetyHeads(n_extra=int(ck.get("n_extra", 0)))
    model.load_state_dict(ck["state_dict"])
    z = C.predict_logits(model, d)
    T = np.array([ck["temperatures"][h] for h in C.HEADS])
    p = 1 / (1 + np.exp(-z / T))
    rj = json.load(open(a.rule_json))
    new = RU.apply(rj["rule"], rj["params"], p, d["resc"], d["veto"], d["sel"], d["L"])
    ar = np.arange(len(new))
    out = {}
    for i, t in enumerate(d["tokens"]):
        v = np.asarray(d["poses16"][i, new[i]], np.float32)
        if new[i] == d["sel"][i] and not np.array_equal(v, np.asarray(ref[t])):
            raise RuntimeError(f"{t}: 덮어쓰지 않았는데 기준과 다르다")
        out[str(t)] = v   # 수정(2026-11-17): 검토 — 키를 일반 str 로(np.str_ 아님)
    if not a.allow_partial:
        assert set(out) == set(ref)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "navsim_pred.pkl.tmp"), "wb") as f:
        pickle.dump(out, f)
    os.replace(os.path.join(a.out_dir, "navsim_pred.pkl.tmp"), os.path.join(a.out_dir, "navsim_pred.pkl"))
    r = RU.risk(p)
    QS = [0.5, 0.75, 0.9, 0.95, 0.99]

    def dist(rr, sel_, veto_, new_):
        a_ = np.arange(len(sel_))
        return dict(override_rate=float((new_ != sel_).mean()),
                    top_flagged_rate=float((rr[a_, sel_] >= rj["params"]["tau"]).mean()) if "tau" in rj["params"] else None,
                    top_risk_quantiles=dict(zip(map(str, QS), np.quantile(rr[a_, sel_], QS).tolist())),
                    top_risk_mean=float(rr[a_, sel_].mean()),
                    all_mode_risk_quantiles=dict(zip(map(str, QS), np.quantile(rr[~veto_], QS).tolist())))
    cmp = None
    if a.compare_dir:   # 같은 헤드·규칙을 navtrain 보류 덤프에 적용한 분포(보고 전용, 어떤 선택에도 쓰지 않음)
        dc = C.load_modes_only(a.compare_dir)
        zc = C.predict_logits(model, dc)
        pc = 1 / (1 + np.exp(-zc / T))
        nc_ = RU.apply(rj["rule"], rj["params"], pc, dc["resc"], dc["veto"], dc["sel"], dc["L"])
        cmp = dict(dir=os.path.abspath(a.compare_dir), n=int(len(nc_)), **dist(RU.risk(pc), dc["sel"], dc["veto"], nc_))
    st = dict(this_split=dist(r, d["sel"], d["veto"], new), navtrain_heldout_compare=cmp, n=int(len(new)), override_rate=float((new != d["sel"]).mean()),
              top_flagged_rate=float((r[ar, d["sel"]] >= rj["params"].get("tau", np.inf)).mean()) if "tau" in rj["params"] else None,
              vetoed_top_rate=float(d["veto"][ar, d["sel"]].mean()), rule=rj["rule"], params=rj["params"],
              heads=os.path.abspath(a.heads), rule_json=os.path.abspath(a.rule_json), modes_dir=os.path.abspath(a.modes_dir),
              ref_pred=os.path.abspath(a.ref_pred), partial=a.allow_partial, tool="tools/navsim/safety_scorer/apply_split.py",
              finished=time.strftime("%F %T"))
    with open(os.path.join(a.out_dir, "apply_stats.json"), "w") as f:
        json.dump(st, f, indent=1, ensure_ascii=False)
    print(json.dumps(st, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
