# 수정(2026-11-30): 새 파일 — 220 기록(metas)만으로 (c) 강제 0 궤적(all_col) 떨림과 대칭 다수결 필터의 효과를 CPU 로 잰다.
#   프레임 = metas(0.1 s). zero = plan_temp 가 모두 0(rescore_speed all_col). 정지 프레임 = speed < 0.1.
#   필터 F_N: 최근 N 프레임(현재 포함) all_col 다수결(> N/2 이면 zero). 대칭(정지 쪽·출발 쪽 어느 쪽으로도 치우치지 않음).
#   필터가 zero → go 로 바꾼 프레임의 desired 는 기록에 없으므로(0 궤적이라 모델 계획이 지워짐) 직전 non-zero 프레임의 desired 로 대신한다(근사).
#   잰 것: 정지 프레임 중 (1) zero 비율, (2) 떨림 창(2 s 창에 zero·non-zero 가 각각 ≥ 20 %) 비율, (3) 필터 뒤 zero 비율,
#          (4) 필터 뒤 '가자'(desired ≥ 0.4)가 연속 ≥ 5 프레임(0.5 s) 이어지는 프레임 비율, (5) 필터가 go → zero 로 바꾼 비율.
#   이것은 기제의 크기 추정일 뿐 폐쇄루프 결과가 아니다(차가 움직이면 이후 장면이 바뀜). 안전(충돌)은 기록으로 알 수 없다.
import json, glob, os
import numpy as np
ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
D = f"{ROOT}/results/b2d_220_failure_diag_20261130"
OUT = f"{ROOT}/results/b2d_agent_fix_20261130/flicker_filter_220.json"
NS = (3, 5, 9, 15)
agg = {k: dict(stall=0, zero=0, flicker=0, **{f"zero_F{n}": 0 for n in NS}, **{f"gorun_F{n}": 0 for n in NS},
               **{f"go2zero_F{n}": 0 for n in NS}, gorun_orig=0) for k in ("fail", "ok")}
per = {}
for tag, base in (("A", f"{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_foldA/b2d220"),
                  ("B", f"{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_foldB/b2d220")):
    for r in json.load(open(f"{D}/per_route_{tag}.json")):
        if not r.get("save"):
            continue
        ms = sorted(glob.glob(f"{base}/save/{r['save']}/metas/*.json"), key=lambda p: int(os.path.basename(p)[:-5]))
        sp, zr, ds = [], [], []
        for p in ms:
            m = json.load(open(p))
            sp.append(float(m["speed"])); zr.append(bool(np.all(np.array(m["plan_temp"]) == 0))); ds.append(float(m["desired_speed"]))
        sp, zr, ds = np.array(sp), np.array(zr), np.array(ds)
        n = len(zr)
        if n == 0:
            continue
        # 직전 non-zero desired(근사)
        dprox = ds.copy(); last = 0.0
        for i in range(n):
            if zr[i]: dprox[i] = last
            else: last = ds[i]
        st = sp < 0.1
        k = "ok" if r["status"] == "Completed" else "fail"
        a = agg[k]
        a["stall"] += int(st.sum()); a["zero"] += int((st & zr).sum())
        w = 20
        cz = np.convolve(zr.astype(float), np.ones(w), "same") / w
        a["flicker"] += int((st & (cz >= 0.2) & (cz <= 0.8)).sum())
        def gorun(go):
            out = np.zeros(n, bool); i = 0
            while i < n:
                if go[i]:
                    j = i
                    while j < n and go[j]: j += 1
                    if j - i >= 5: out[i:j] = True
                    i = j
                else: i += 1
            return out
        go0 = (~zr) & (ds >= 0.4)
        a["gorun_orig"] += int((st & gorun(go0)).sum())
        row = dict(status=r["status"], scen=r["scen_type"], stall=int(st.sum()), zero=int((st & zr).sum()))
        for N in NS:
            c = np.convolve(zr.astype(float), np.ones(N), "full")[:n]   # 최근 N(현재 포함) — 인과적
            f = c > N / 2
            go = (~f) & (np.where(zr, dprox, ds) >= 0.4)
            a[f"zero_F{N}"] += int((st & f).sum())
            a[f"gorun_F{N}"] += int((st & gorun(go)).sum())
            a[f"go2zero_F{N}"] += int((st & f & ~zr).sum())
            row[f"zero_F{N}"] = int((st & f).sum()); row[f"gorun_F{N}"] = int((st & gorun(go)).sum())
        per[f"{tag}:{r['route']}"] = row
res = {}
for k, a in agg.items():
    s = max(a["stall"], 1)
    res[k] = {"stall_s": a["stall"] * 0.1, "frac_zero": a["zero"] / s, "frac_flicker_window": a["flicker"] / s,
              "frac_gorun_orig": a["gorun_orig"] / s,
              **{f"F{N}": dict(frac_zero=a[f"zero_F{N}"] / s, frac_gorun=a[f"gorun_F{N}"] / s, frac_go2zero=a[f"go2zero_F{N}"] / s) for N in NS}}
json.dump(dict(summary=res, per_route=per), open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))
