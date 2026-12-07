# 학습 중 체크포인트 자동 검증: run 디렉터리를 감시하다 새 ppo_*_steps.zip 이 생기면 고정 검증 경로(벤치마크와 다른 seed)로 평가,
#   종합 점수가 가장 좋은 체크포인트를 best.zip 으로 복사. 학습용과 별도의 CARLA 서버를 쓴다.
#   (sv 컨테이너) python3 rl/pid_track/eval_ckpts.py --host 172.18.0.1 --port 2400 --run rl/pid_track/runs/res_v2
#   점수(낮을수록 좋음) = 각 지표를 잔차 v1 650k(벤치마크) 값으로 나눈 합 + 실패당 3.
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="localhost")
ap.add_argument("--port", type=int, default=2400)
ap.add_argument("--run", required=True)
ap.add_argument("--seed", type=int, default=7, help="검증 경로 seed (벤치마크 seed 0 과 겹치지 않게)")
ap.add_argument("--speeds", default="30,50,80")
ap.add_argument("--extra", default="", help="쉼표로 구분한 추가 zip(기준 비교용, 예: res_v1 650k)")
ap.add_argument("--once", action="store_true")
a = ap.parse_args()

REF = dict(cte_rms=0.08, v_err_rms=0.42, v_over=1.17, jerk_rms=4.2)     # 정규화 기준 (res_v1 650k)
REF_STOP = 0.6
HERE = os.path.dirname(os.path.abspath(__file__))
out_root = os.path.join(a.run, "val")
os.makedirs(out_root, exist_ok=True)
tab_p = os.path.join(out_root, "scores.json")
tab = json.load(open(tab_p)) if os.path.exists(tab_p) else {}


def score(eps):
    s = sum(np.nanmean([e[k] for e in eps]) / r for k, r in REF.items())
    st = [abs(e["stop_err"]) if np.isfinite(e["stop_err"]) else 5.0 for e in eps if e["kind"] == "stop"]   # 정지선 무시 = 5 m
    s += (np.mean(st) / REF_STOP) if st else 0.0
    fail = sum(1 for e in eps if e["done"] < 0.5)
    return float(s + 3.0 * fail), fail


def evaluate(zp, name):
    od = os.path.join(out_root, name)
    for k in range(3):                                      # 서버 죽으면(watchdog 재기동) 다시
        r = subprocess.run([sys.executable, os.path.join(HERE, "baseline.py"), "--host", a.host, "--port", str(a.port), "--ctrl", "cascade",
                            "--policy", zp, "--speeds", a.speeds, "--n", "1", "--seed", str(a.seed), "--out", od],
                           capture_output=True, text=True)
        if r.returncode == 0:
            break
        print(f"[eval] {name} 실패({k}): {r.stderr[-300:]}", flush=True)
        time.sleep(90)
    else:
        return None
    eps = json.load(open(os.path.join(od, "episodes.json")))
    sc, fail = score(eps)
    m = {k: float(np.nanmean([e[k] for e in eps])) for k in list(REF) + ["stop_err", "a_lon_min"]}
    return dict(score=sc, fail=fail, n=len(eps), **m)


def step_of(p):
    m = re.search(r"_(\d+)_steps\.zip$", p)
    return int(m.group(1)) if m else -1


while True:
    todo = [("ref_" + os.path.basename(os.path.dirname(p)) + "_" + os.path.basename(p)[:-4], p) for p in a.extra.split(",") if p]
    todo += [(os.path.basename(p)[:-4], p) for p in sorted(glob.glob(os.path.join(a.run, "ppo_*_steps.zip")), key=step_of)]
    if os.path.exists(os.path.join(a.run, "final.zip")):
        todo.append(("final", os.path.join(a.run, "final.zip")))
    for name, p in todo:
        if name in tab:
            continue
        time.sleep(5)                                       # 저장 중인 파일 방지
        res = evaluate(p, name)
        if res is None:
            continue
        tab[name] = res | dict(path=p)
        json.dump(tab, open(tab_p, "w"), indent=1)
        cand = {k: v for k, v in tab.items() if os.path.dirname(os.path.abspath(v["path"])) == os.path.abspath(a.run)}
        best = min(cand, key=lambda k: cand[k]["score"]) if cand else None
        print(f"[eval] {name:22s} score {res['score']:.2f} fail {res['fail']} cte {res['cte_rms']:.3f} v_err {res['v_err_rms']:.2f} "
              f"v_over {res['v_over']:.2f} jerk {res['jerk_rms']:.2f} stop {res['stop_err']:.2f} | best {best}", flush=True)
        if best == name:
            shutil.copy(p, os.path.join(a.run, "best.zip"))
    if a.once or "final" in tab:
        break
    time.sleep(60)
