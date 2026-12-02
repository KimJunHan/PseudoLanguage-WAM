# 수정(2026-11-19): 새 파일 — 교사 캐시 색인 순서 + 파일 수정 시각(.pt mtime)으로 실제 생성 배치를 복원한다(읽기 전용).
#   생성기는 배치(최대 16)마다 생성 → 순전파 → 행마다 7 파일 저장·색인 1 줄 순서로 쓴다. 같은 배치의 저장은 연속(수 초 안)이고
#   배치 사이에는 생성 시간(수십 초) 간격이 있다. 색인 순서대로 action 폴더(마지막 저장 폴더) mtime 간격이 gap_s 보다 크면 배치 경계.
#   배치 크기 ≠ 16 인 묶음(=짧은 배치)·색인 순서 역전·실행 간 큰 공백(재개 후보)을 보고한다.
import argparse, json, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--index", nargs="+", required=True)
ap.add_argument("--folder", default="action")
ap.add_argument("--gap_s", type=float, default=8.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
res = {}
for ip in a.index:
    toks = [json.loads(l)["token"] for l in open(ip) if l.strip()]
    mt = [os.stat(os.path.join(a.root, a.folder, t + ".pt")).st_mtime for t in toks]
    mt0 = [os.stat(os.path.join(a.root, "context", t + ".pt")).st_mtime for t in toks]
    groups, cur = [], [0]
    for i in range(1, len(toks)):
        if mt0[i] - mt[i - 1] > a.gap_s:
            groups.append(cur); cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    sizes = [len(g) for g in groups]
    nonmono = sum(1 for i in range(1, len(toks)) if mt0[i] < mt[i - 1] - 1e-3)
    gaps = sorted(((mt0[g[0]] - mt[groups[k - 1][-1]]), k) for k, g in enumerate(groups) if k > 0)
    within = max(mt[g[-1]] - mt0[g[0]] for g in groups)
    short = [dict(group=k, start_line=g[0], size=len(g), first_token=toks[g[0]], last_token=toks[g[-1]]) for k, g in enumerate(groups) if len(g) != 16]
    r = dict(n=len(toks), n_groups=len(groups), size_hist={str(s): sizes.count(s) for s in sorted(set(sizes))},
             non_monotonic=nonmono, max_within_group_s=round(within, 3), min_between_gap_s=round(gaps[0][0], 3) if gaps else None,
             largest_gaps_s=[(round(x, 1), k, groups[k][0]) for x, k in gaps[-5:]],
             first_mtime=min(mt0), last_mtime=max(mt), short_groups=short)
    res[os.path.basename(ip)] = r
    print(os.path.basename(ip), json.dumps({k: v for k, v in r.items() if k != "short_groups"}), "short:", short, flush=True)
json.dump(res, open(a.out, "w"), indent=1)
