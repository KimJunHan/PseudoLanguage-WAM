# 수정(2026-11-17): 새 파일 — 뱅크 초기화 스모크용 info 부분집합(원본 pkl 무수정). 같은 log 의 연속 창 n1 개 + 다음 log 의 창 n2 개.
#   사용: python make_subset.py <in.pkl> <out.pkl> n1 n2 [key]   (key = 장면 키, 기본 scene_token)
import pickle
import sys

src, dst, n1, n2 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
key = sys.argv[5] if len(sys.argv) > 5 else "scene_token"
d = pickle.load(open(src, "rb"))
infos = d["infos"] if isinstance(d, dict) else d
order = []
for x in infos:
    if not order or order[-1] != x[key]:
        order.append(x[key])
logk = "log_name" if "log_name" in infos[0] else key
first = {}
for x in infos:
    first.setdefault(x[key], x[logk])
keep = order[:n1]
l0 = first[order[0]]
nxt = [s for s in order if first[s] != l0][:n2]
keep = set(keep + nxt)
sub = [x for x in infos if x[key] in keep]
out = dict(d, infos=sub) if isinstance(d, dict) else sub
pickle.dump(out, open(dst, "wb"))
print(f"{len(keep)} 장면, {len(sub)} 프레임 -> {dst}")
