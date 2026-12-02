# 신규(2026-11-23): navtest EPDMS ≥ 90 작업 — 학습 자료 확장용 사슬 목록. 기존 소스 무수정.
"""select_chains.py 를 예산 무제한으로 돌린 chains_all.npz(tune 로그 36,205 token, held 로그 36,839 token)와 기존 chains.npz(tune 9,002 / held 9,005)
로 chains_ext.npz 를 만든다. 순서 = [tune 새 token(기존 tune 에 없던 것), 기존 tune, 기존 held]. held 는 기존 9,005 token 그대로(held 로그의 나머지는
쓰지 않는다 — 보류 분할을 넓히지 않음). split: 'tune'(새+기존) / 'held'. 사슬·직전 관계는 chains_all 에서 그대로 가져오고, 기존 파일과 같은지 단언.
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--all", required=True)
ap.add_argument("--old", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
A = dict(np.load(a.all)); O = dict(np.load(a.old))   # npz 지연 읽기를 피해 한 번에 적재
at = A["tokens"].astype(str); ot = O["tokens"].astype(str)
ia = {t: i for i, t in enumerate(at)}
old_tune = ot[O["split"] == "tune"]; old_held = ot[O["split"] == "held"]
for j, t in enumerate(ot):
    i = ia[t]
    assert A["split"][i] == O["split"][j] and A["prev"][i] == O["prev"][j] and A["rank"][i] == O["rank"][j] and A["ts_us"][i] == O["ts_us"][j], t
s_old = set(ot)
new_tune = [t for t in at[A["split"] == "tune"] if t not in s_old]
order = [ia[t] for t in new_tune] + [ia[t] for t in old_tune] + [ia[t] for t in old_held]
keep = set(order)
# 직전 token 이 목록 안에 있어야 한다(held 는 기존 사슬이 통째로 담겼으므로 성립)
for i in order:
    p = A["prev"][i]
    assert p == "" or ia[p] in keep, f"직전 token 이 목록 밖: {at[i]}"
rk = A["rank"][order]
assert not ((rk >= 5000) & (rk < 35000)).any()
np.savez(a.out, tokens=A["tokens"][order], split=A["split"][order], log=A["log"][order], ts_us=A["ts_us"][order], chain=A["chain"][order],
         prev=A["prev"][order], rank=rk)
man = dict(n=len(order), n_tune_new=len(new_tune), n_tune_old=len(old_tune), n_held=len(old_held),
           tune_logs=int(len(np.unique(A["log"][order][:len(new_tune) + len(old_tune)]))), src_all=a.all, src_old=a.old,
           tool="tools/navsim/epdms90/make_chains_ext.py")
json.dump(man, open(a.out.replace(".npz", ".json"), "w"), indent=1)
print(man)
