# 신규(2026-12-01): GGS 교사 기하 npz(docs/ggs_planner_design_20261201.md §3.6). CPU 전용, 기존 소스 무수정.
#   교사 캐시 색인(data/navsim/laq_cache/_index/teacher_*.jsonl — 교차 적합: token 마다 자기를 학습하지 않은 교사 답 하나)의 gen_text 를
#   tools/navsim/epdms92_lang/teacher_answers.encode(엄격 파서, ego 좌표 x 전방·y 왼쪽)로 바꿔 info pkl 의 모든 token 에 대해 저장한다.
#   교사 답이 없는 token·파싱 실패는 건너뛰지 않고 예외로 멈춘다.
#   사용: PYTHONPATH=. python tools/navsim/ggs/build_teacher_geom.py --pkl data/infos/navsim_20261019/navsim_navtrain.pkl \
#           --out results/ggs_20261201/teacher_geom_navtrain.npz
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "epdms92_lang"))
import teacher_answers as TA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--index", default=os.path.join(ROOT, "data/navsim/laq_cache/_index"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cb = TA.NT.configure(os.path.join(TA.CB_DIR, "navsim_action_codebook.npz"), os.path.join(TA.CB_DIR, "navsim_intent_thresholds.json"))
    want = set(i["token"] for i in pickle.load(open(a.pkl, "rb"))["infos"])
    recs = {}
    for f in sorted(glob.glob(os.path.join(a.index, "teacher_*.jsonl"))):
        for line in open(f):
            i = line.find('"token": "')
            tok = line[i + 10:i + 26]
            if tok not in want:
                continue
            d = json.loads(line)
            assert d["token"] == tok
            if tok in recs:
                raise RuntimeError(f"token {tok} 이 색인에 두 번")
            recs[tok] = (d["teacher"], d["part"], d["gen_text"])
        print(f"{os.path.basename(f)} 누적 {len(recs)} ({time.time() - t0:.0f}s)", flush=True)
    miss = want - set(recs)
    if miss:
        raise RuntimeError(f"교사 답 없는 token {len(miss)} 개, 예 {sorted(miss)[:5]}")
    toks = np.array(sorted(want))
    n = len(toks)
    OBJ = np.zeros((n, 8, TA.F_OBJ), np.float32); MP = np.zeros((n, TA.F_MAP), np.float32)
    TE = np.empty(n, "<U1"); PA = np.empty(n, "<U8")
    for i, t in enumerate(toks):
        te, pa, txt = recs[t]
        try:
            parsed, _ = TA.NT.parse_answer(txt)
        except Exception as e:
            raise RuntimeError(f"파싱 실패 token {t}: {e}\n{txt[:300]}")
        o, m, _, _, _ = TA.encode(parsed, cb)
        OBJ[i], MP[i], TE[i], PA[i] = o, m, te, pa
        if i % 20000 == 0:
            print(f"encode {i}/{n} ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(a.out, tokens=toks, teacher=TE, part=PA, obj=OBJ, mp=MP,
                        meta=json.dumps(dict(pkl=a.pkl, n=n, F_OBJ=TA.F_OBJ, F_MAP=TA.F_MAP, frame="ego x 전방 y 왼쪽")))
    st = dict(n=n, n_obj_mean=float(OBJ[..., 0].sum(1).mean()), map_valid=float(MP[:, 0].mean()), seconds=time.time() - t0)
    json.dump(st, open(a.out.replace(".npz", "_stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False), "\nGEOM_DONE", flush=True)


if __name__ == "__main__":
    main()
