# 신규(2026-12-01): NAVSIM NC 실패 상대 종류를 새 최종 선택(agswitch, 에이전트 기하 교체 판정기) 기준으로 재집계 — 코디네이터 12-01.
#   navsim_breakdown.py 의 nc_split 규칙과 같다(공식 CSV token NC: 0 = 행위자 과실 충돌, 0.5 = 정적 물체만). 기존 채점 CSV 만 읽음(CPU).
#   비교용으로 수정 전(_safetyfilter_ec_switch)도 같은 코드로 다시 내어 기존 보고값 재현을 확인한다. 출력 results/eval_breakdown_20261201/navsim/nc_split_agswitch.json
import glob, json, os
import numpy as np, pandas as pd
ROOT = "/home1/irteam/data-vol1/src/HiP-AD"
EV = f"{ROOT}/evaluation/grpo_navsim_safe_20261116"
def split(nc):
    nc = np.asarray(nc, float)
    return {"n": int(len(nc)), "NC0": int((nc == 0).sum()), "NC05": int((nc == 0.5).sum()), "other": int((~np.isin(nc, [0, 0.5, 1])).sum())}
out = {}
for tag in ("switch", "agswitch"):
    out[tag] = {}
    for s in range(3):
        f = glob.glob(f"{EV}/full_s{s}_safetyfilter_ec_{tag}/epdms/*.csv"); assert len(f) == 1, f
        df = pd.read_csv(f[0], index_col=0); avg = df[df.token == "average_all_frames"].iloc[0]; df = df[df.token != "average_all_frames"]
        assert len(df) == 12146 and df.valid.all() and abs(df.score.mean() - float(avg.score)) < 1e-9
        f2 = glob.glob(f"{EV}/full_s{s}_navhard_safetyfilter_ec_{tag}/epdms/*.csv"); assert len(f2) == 1, f2
        dh = pd.read_csv(f2[0], index_col=0); dh = dh[dh.token.str.len().isin([16, 17])]
        st1 = dh[dh["no_at_fault_collisions_stage_one"].notna()]; st2 = dh[dh["no_at_fault_collisions_stage_two"].notna()]
        assert len(st1) == 450 and len(st2) == 5462, (len(st1), len(st2))
        out[tag][s] = {"navtest_EPDMS": 100 * float(avg.score), "navtest": split(df.no_at_fault_collisions),
                       "navhard_s1": split(st1["no_at_fault_collisions_stage_one"]), "navhard_s2": split(st2["no_at_fault_collisions_stage_two"]),
                       "src": [f[0], f2[0]]}
        o = out[tag][s]; print(tag, s, round(o["navtest_EPDMS"], 2), o["navtest"], o["navhard_s1"], o["navhard_s2"])
os.makedirs(f"{ROOT}/results/eval_breakdown_20261201/navsim", exist_ok=True)
json.dump(out, open(f"{ROOT}/results/eval_breakdown_20261201/navsim/nc_split_agswitch.json", "w"), indent=1)
