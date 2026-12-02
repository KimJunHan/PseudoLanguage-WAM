# 수정(2026-11-30): 새 파일 — 정지 프레임의 제어 기제 분해(CPU, 기록만 읽음).
#   z  : plan_speed_5hz 가 정확히 0(= plan_decoder.rescore_speed 의 all_col → reg*(1-all_col) 강제 정지)
#   lo : 0 은 아니지만 desired_speed < 0.4(정지 스타일/저속 모드 선택 → PID 제동)
#   go : desired_speed >= 0.4(가자는 계획인데 v<0.1: 물리적 걸림 또는 프레임 사이 제동/가속 떨림)
import json, glob, os, sys
import numpy as np
ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
OUT = f"{ROOT}/results/b2d_220_failure_diag_20261130"
res = {}
for tag, base in (("A", f"{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_foldA/b2d220"),
                  ("B", f"{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_foldB/b2d220")):
    R = json.load(open(f"{OUT}/per_route_{tag}.json"))
    for r in R:
        if not r.get("save"):
            continue
        ms = sorted(glob.glob(f"{base}/save/{r['save']}/metas/*.json"), key=lambda p: int(os.path.basename(p)[:-5]))
        z = lo = go = n = flip = 0; zall = nall = 0; prev = None
        for p in ms:
            m = json.load(open(p))
            pt = np.array(m["plan_temp"]); zero = bool(np.all(pt == 0))
            nall += 1; zall += zero
            if m["speed"] < 0.1:
                n += 1
                if zero: z += 1
                elif m["desired_speed"] < 0.4: lo += 1
                else: go += 1
                b = m["desired_speed"] < 0.4
                if prev is not None and b != prev: flip += 1
                prev = b
        res[f"{tag}:{r['route']}"] = dict(status=r["status"], scen=r["scen_type"], stall_frames=n,
                                         f_zero=z / max(n, 1), f_lowdv=lo / max(n, 1), f_go=go / max(n, 1),
                                         flips_per_min=flip / max(n * 0.1 / 60, 1e-6), f_zero_all=zall / max(nall, 1))
json.dump(res, open(f"{OUT}/stall_mechanism.json", "w"), indent=1)
for st in ("fail", "Completed"):
    sel = [v for v in res.values() if (v["status"] != "Completed") == (st == "fail")]
    sf = sum(v["stall_frames"] for v in sel)
    w = lambda k: sum(v[k] * v["stall_frames"] for v in sel) / max(sf, 1)
    print(st, len(sel), "stall_s", sf * 0.1, "zero", round(w("f_zero"), 3), "lowdv", round(w("f_lowdv"), 3), "go", round(w("f_go"), 3),
          "zero_all_frames", round(np.mean([v["f_zero_all"] for v in sel]), 3))
