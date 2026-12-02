# 신규(2026-11-23): EC 일관성 선택 — 모델 입력과 같은 출처(infos pkl)의 자차 자세·속도·가속도와 공식 이웃(직전 token) 관계 추출. 기존 소스 무수정.
"""infos pkl(navtrain/navtest/navhard)의 평가 프레임(navsim_token)마다 ego = [x, y, heading(ego2global 후륜축), vx, vy, ax, ay(ego_status)],
log_name, timestamp 를 저장한다. 선택 규칙의 운동학 특징은 학습(navtrain)·적용(navtest/navhard) 모두 이 값을 쓴다(같은 출처).
--tokens npz 를 주면 그 token 만(없으면 오류). 산출 npz: tokens, ego (n,7) float64, log, ts_us.
사용: python tools/navsim/ec_consistency/ego_from_infos.py --infos <pkl> --out <npz> [--tokens <npz with tokens>]
"""
import argparse
import pickle

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", default=None)
    a = ap.parse_args()
    infos = pickle.load(open(a.infos, "rb"))["infos"]
    rec = {}
    for x in infos:
        t = x.get("navsim_token")
        if not x.get("is_eval_frame") or t is None:
            continue
        T = np.asarray(x["ego2global"], np.float64)
        h = float(np.arctan2(T[1, 0], T[0, 0]))
        es = np.asarray(x["ego_status"], np.float64).reshape(-1)
        v = np.array([T[0, 3], T[1, 3], h, es[0], es[1], es[2], es[3]])
        if t in rec and not np.array_equal(rec[t][0], v):
            raise RuntimeError(f"{t}: 같은 token 의 평가 프레임 값이 다르다")
        rec[t] = (v, x["log_name"], int(x["timestamp"]))
    toks = [str(t) for t in np.load(a.tokens)["tokens"]] if a.tokens else sorted(rec)
    miss = [t for t in toks if t not in rec]
    if miss:
        raise RuntimeError(f"infos 에 없는 token {len(miss)} 개")
    np.savez(a.out, tokens=np.array(toks, "U64"), ego=np.stack([rec[t][0] for t in toks]), log=np.array([rec[t][1] for t in toks], "U64"),
             ts_us=np.array([rec[t][2] for t in toks], np.int64))
    print(f"[완료] {a.out} {len(toks)} token")


if __name__ == "__main__":
    main()
