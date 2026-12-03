# 수정(2026-12-03): 장면 경계 초기화 재기준 사본(tools/selstack 원본에서 결과 경로·패키지 이름만 치환, 계산 동일).
# 신규(2026-12-02): 데이터셋 공통 선택 스택 — NAVSIM 비트·점수 동일성 검사(CPU, 선택·튜닝 없음).
"""현재 NAVSIM 최종(pcm_ag_lang θ0, evaluation/grpo_navsim_safe_20261116/full_s{s}[_navhard]_safetyfilter_ec_agswitch) 을
공통 구현(tools/selstack/core.py·geom.py)으로 다시 만들어 저장된 산출과 비교한다.
NAVSIM 어댑터 부분(자료 적재·사슬 직전 관계·지도 mf·교사 답 lf·안전 헤드 추론)은 기존 함수를 그대로 부르고,
공통 구현으로 바꾼 부분(에이전트 기하 af, 운동학 쌍 특징·EC 벌점, 규칙 A·EC 선택, 판정기 특징·순차 선택)은 원본과 비트 대조한다.
단언: af == agfeat.compute_dir(비트), kin == switch_lib.kin_all(비트), 선택 == 저장 picks.npz new(전 token),
      선택 궤적 == 저장 navsim_pred.pkl(비트) → 공식 채점 입력이 같으므로 점수 동일(저장 EPDMS csv 를 다시 읽어 보고).
사용(navsim env): $NAVSIM_PY tools/selstack/parity_navsim.py --seed 0 --split navtest --out results/rebaseline_scenereset_20261203/selstack/parity_navsim
"""
import argparse
import glob
import json
import os
import pickle  # 신뢰 자료: 저장소 자체 산출(pred 사전·sklearn 모델)
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
NV = os.path.join(ROOT, "tools", "navsim")
for sub in ("epdms91", "epdms92", "epdms92_lang", "epdms90", "ec_consistency"):
    sys.path.insert(0, os.path.join(NV, sub))
sys.path.insert(0, ROOT)
import apply_ec_split as AE  # noqa: E402
import switch_lib as SL  # noqa: E402
from switch_lib import C, E  # noqa: E402
import langfeat as LF  # noqa: E402
import mapfeat92 as MF  # noqa: E402
import agfeat as AGO  # noqa: E402
from tools.rebaseline_scenereset.selstack import core as K  # noqa: E402
from tools.rebaseline_scenereset.selstack import geom as G  # noqa: E402

EV = os.path.join(ROOT, "evaluation/grpo_navsim_safe_20261116")


def navsim_ag(z, poses):
    """NAVSIM 어댑터: 덤프 라이다 좌표 → ego 배열 → geom.ag_block (agfeat.features_block 과 같은 변환 식)."""
    n = len(z["tokens"]); out = np.zeros((n, 16, len(G.AG_NAMES)), np.float32)
    rect = (AGO.XA, AGO.XB, AGO.HW)
    for s in range(0, n, 64):
        sl = slice(s, min(n, s + 64))
        box = z["ag_boxes"][sl].astype(np.float64)
        l2e = z["lidar2ego"][sl].astype(np.float64)
        ctr = AGO.to_ego(l2e, box[..., :2])
        tj = AGO.to_ego(l2e, z["ag_trajs"][sl].astype(np.float64)[..., :AGO.NT, :])
        yaw0 = box[..., 6] + np.arctan2(l2e[:, 1, 0], l2e[:, 0, 0])[:, None]
        vel = AGO.to_ego(l2e, box[..., 7:9]) - AGO.to_ego(l2e, np.zeros_like(box[..., 7:9]))
        L = np.maximum(box[..., 3], 0.1); W = np.maximum(box[..., 4], 0.1)
        vru = np.isin(z["ag_labels"][sl], (1, 2))
        out[sl] = G.ag_block(poses[sl], z["ag_scores"][sl], ctr, yaw0, vel, L, W, vru, tj, z["ag_traj_scores"][sl].astype(np.float64),
                             rect, dt=0.5, thr=AGO.THR, cap=AGO.CAP)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--split", choices=["navtest", "navhard"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    tag = f"full_s{a.seed}" + ("_navhard" if a.split == "navhard" else "")
    fin = os.path.join(EV, f"{tag}_safetyfilter_ec_agswitch")
    st = json.load(open(os.path.join(fin, "apply_stats.json")))
    z = np.load(os.path.join(st["modes_dir"], "modes.npz"))
    d = C.load_modes_only(st["modes_dir"]); d["cmd"] = z["cmd"]
    toks = [str(t) for t in d["tokens"]]
    infos = "data/infos/navsim_20261019/navsim_navtest.pkl" if a.split == "navtest" else "data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl"
    rec = AE.infos_table(os.path.join(ROOT, infos))
    prev = AE.prev_navtest(toks, rec) if a.split == "navtest" else AE.prev_navhard(toks)
    order = AE.topo(toks, prev)
    # 공통 af vs 원본 agfeat (덤프 순서)
    af_new = navsim_ag(z, z["poses16"].astype(np.float64))
    af_old = np.load(os.path.join(st["modes_dir"], "agfeat.npz"))["af"]
    if not np.array_equal(af_new, af_old):
        raise RuntimeError(f"af 불일치 최대 {np.abs(af_new - af_old).max()}")
    mz = np.load(os.path.join(st["modes_dir"], "mapfeat.npz")); assert np.array_equal(mz["tokens"], z["tokens"])
    d["mf"] = mz["mf"].astype(np.float64); d["af"] = af_new.astype(np.float64)
    D = {k: v[order] for k, v in d.items()}
    D["tokens"] = np.array(toks)[order]
    D["poses"] = D["poses16"].astype(np.float64)
    D["ego"] = np.stack([rec[t][0] for t in D["tokens"]])
    pos = {t: i for i, t in enumerate(D["tokens"])}
    D["prev"] = np.array([pos[prev[t]] if t in prev else -1 for t in D["tokens"]])
    A = dict(np.load(st["lang_ans"]))
    D["lf"] = LF.lang_features(D, LF.own_index(D, A), A).astype(np.float64)
    risk, p = E.safety_risk(D, st["heads"])
    rule = st["rule"]
    ecdir = os.path.join(ROOT, "results/navsim_ec_consistency_20261123/select_s0")
    lh = pickle.load(open(os.path.join(ecdir, "learned_head.pkl"), "rb"))
    lam = json.load(open(os.path.join(ecdir, "chosen.json")))["lam"]
    F_new = G.kin_all(D, dt=0.5, sh=1)
    F_old = SL.kin_all(D)
    if not np.array_equal(F_new, F_old, equal_nan=True):
        raise RuntimeError("kin 특징 불일치")
    pen = G.ec_pen_table(lh["model"], F_new)
    mm = pickle.load(open(st["models"], "rb"))[a.seed]
    groups = tuple(mm["groups"])
    P = K.prep(D, p, None)
    new, cc = K.sequential(D, risk, p, P, rule, pen, lam, mm["model"], 0.0, groups, "riskcap", return_c=True)
    pk = np.load(os.path.join(fin, "picks.npz"))
    ip = {t: i for i, t in enumerate(pk["tokens"].astype(str))}
    old = np.array([pk["new"][ip[t]] for t in D["tokens"]])
    oldc = np.array([pk["c"][ip[t]] for t in D["tokens"]])
    n_diff = int((new != old).sum()); n_diffc = int((cc != oldc).sum())
    pred = pickle.load(open(os.path.join(fin, "navsim_pred.pkl"), "rb"))
    n_pred = sum(int(not np.array_equal(np.asarray(D["poses16"][i, new[i]], np.float32), np.asarray(pred[str(t)]))) for i, t in enumerate(D["tokens"]))
    csv = sorted(glob.glob(os.path.join(fin, "epdms", "*.csv")))[-1]
    import csv as _c
    rows = list(_c.DictReader(open(csv)))
    sc = [float(r["score"]) for r in rows if not str(r.get("token", "")).startswith("average") and r.get("valid", "True") in ("True", "true", "1")]
    avg = [r for r in rows if str(r.get("token", "")).startswith("average")]
    res = dict(seed=a.seed, split=a.split, n=len(new), pick_mismatch=n_diff, c_mismatch=n_diffc, pred_mismatch=n_pred,
               af_bit_identical=True, kin_bit_identical=True, switch_rate=float((new != cc).mean()),
               stored_epdms_csv=os.path.relpath(csv, ROOT), stored_score_average=(float(avg[0]["score"]) if avg else float(np.mean(sc))),
               parity=bool(n_diff == 0 and n_pred == 0), seconds=round(time.time() - t0, 1))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"parity_{a.split}_s{a.seed}.json"), "w"), indent=1)
    print(json.dumps(res), flush=True)
    if not res["parity"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
