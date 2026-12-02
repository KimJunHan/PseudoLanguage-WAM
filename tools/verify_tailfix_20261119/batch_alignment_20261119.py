# 수정(2026-11-19): 새 파일 — 색인 줄 경계마다 "직전 줄의 마지막 저장(action) → 이 줄의 첫 저장(context)" 간격을 재서,
#   16 배수 경계(배치 16 이면 생성+순전파 시간만큼 김)와 그 밖 경계(같은 배치 안 연속 저장 = 짧음)를 비교한다(읽기 전용).
#   배치 정렬이 어긋난 곳(재개·짧은 배치)이 있으면 16 배수가 아닌 경계에 생성 시간 수준의 간격이 나타나고 16 배수 경계에는 짧은 간격이 나타난다.
import argparse, json, os
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True); ap.add_argument("--index", nargs="+", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
res = {}
for ip in a.index:
    toks = [json.loads(l)["token"] for l in open(ip) if l.strip()]
    c = np.array([os.stat(os.path.join(a.root, "context", t + ".pt")).st_mtime for t in toks])
    e = np.array([os.stat(os.path.join(a.root, "action", t + ".pt")).st_mtime for t in toks])
    write = e - c                                  # 한 표본 7 파일 저장 시간
    gap = c[1:] - e[:-1]                           # 경계 i(줄 i-1 → i), i=1..n-1
    pos = np.arange(1, len(toks))
    al = pos % 16 == 0
    ga, gn = gap[al], gap[~al]
    # 배치 생성 시간 하한 추정: 16 배수 경계 간격의 1 백분위
    thr = float(np.percentile(ga, 1))
    sus_nonaligned = [(int(p), round(float(g), 2)) for p, g in zip(pos[~al], gn) if g >= min(thr, 20.0)]
    short_aligned = [(int(p), round(float(g), 2)) for p, g in zip(pos[al], ga) if g < 20.0]
    r = dict(n=len(toks), tail=len(toks) % 16, aligned_gap_s=dict(min=round(float(ga.min()), 2), p1=round(thr, 2), median=round(float(np.median(ga)), 2), max=round(float(ga.max()), 2)),
             nonaligned_gap_s=dict(median=round(float(np.median(gn)), 3), p99=round(float(np.percentile(gn, 99)), 3), max=round(float(gn.max()), 2)),
             write_s=dict(median=round(float(np.median(write)), 3), max=round(float(write.max()), 2)),
             nonaligned_gaps_ge_min_thr_or_20s=sus_nonaligned[:50], n_nonaligned_suspicious=len(sus_nonaligned),
             aligned_gaps_lt_20s=short_aligned[:50], n_aligned_short=len(short_aligned),
             span_h=round(float(e.max() - c.min()) / 3600, 2))
    res[os.path.basename(ip)] = r
    print(os.path.basename(ip), json.dumps(r), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
