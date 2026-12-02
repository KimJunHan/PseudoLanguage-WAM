# 수정(2026-11-30): 새 파일 — 공식 HiP-AD 대조 실험용 경로 묶음 생성(bench2drive220.xml 에서 route 요소만 그대로 복사). CPU.
#   failing50: 폴드 A 또는 B 에서 실패한 50 경로, ok10: 두 폴드 모두 DS 100 으로 완주한 경로 중 시나리오 유형이 서로 다른 10 개(고정 규칙: 경로 id 오름차순 첫 번째).
import json, re, csv
ROOT = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
OUT = f"{ROOT}/results/b2d_220_failure_diag_20261130"
src = open(f"{ROOT}/bench2drive/leaderboard/data/bench2drive220.xml").read()
blocks = {m.group(1): m.group(0) for m in re.finditer(r'<route id="(\d+)".*?</route>', src, re.S)}
S = json.load(open(f"{OUT}/summary.json"))["routes"]
A = {r["route"]: r for r in json.load(open(f"{OUT}/per_route_A.json"))}
B = {r["route"]: r for r in json.load(open(f"{OUT}/per_route_B.json"))}
fail = sorted({k.split(":")[1] for k in S}, key=int)
ok, seen = [], set()
for rid in sorted(A, key=int):
    if A[rid]["ds"] >= 99.99 and B[rid]["ds"] >= 99.99 and A[rid]["scen_type"] not in seen:
        ok.append(rid); seen.add(A[rid]["scen_type"])
    if len(ok) == 10:
        break
for name, ids in (("failing50", fail), ("ok10", ok)):
    with open(f"{OUT}/control_{name}.xml", "w") as fh:
        fh.write("<?xml version='1.0' encoding='utf-8'?>\n<routes>\n")
        for i in ids:
            fh.write("   " + blocks[i] + "\n")
        fh.write("</routes>\n")
with open(f"{OUT}/failing_routes.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["route", "scenario", "fold_A_status", "fold_A_ds", "cat_A", "fold_B_status", "fold_B_ds", "cat_B"])
    for i in fail:
        w.writerow([i, A[i]["scen_type"], A[i]["status"], round(A[i]["ds"], 1), S.get(f"A:{i}", {}).get("cat", ""),
                    B[i]["status"], round(B[i]["ds"], 1), S.get(f"B:{i}", {}).get("cat", "")])
print(len(fail), len(ok), ok)
