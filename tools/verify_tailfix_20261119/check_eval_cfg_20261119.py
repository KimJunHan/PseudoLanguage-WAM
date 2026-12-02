# 수정(2026-11-19): 새 파일 — 평가 전용 tailfix config 가 원본 config 와 "평가 교사 캐시 루트"만 다른지 구조적으로 확인(CPU, 모델 미적재).
#   두 config 를 mmcv 로 해석 → tailfix 쪽의 새 변수(teacher_cache_root_eval·teacher_loader_eval) 제거 → 새 루트 문자열을 원본 루트로
#   바꾼 뒤 전체 dict 가 같아야 하고, 실제로 바뀐 위치(경로 목록)를 기록한다. navhard 는 make_navhard_test_cfg.py 로 만든 두 config 를 비교.
import argparse, json
from mmcv import Config
ap = argparse.ArgumentParser()
ap.add_argument("--pair", nargs=4, action="append", metavar=("NAME", "ORIG", "FIX", "NEWROOT"), required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def walk(x, y, path, diffs):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            if k not in x or k not in y:
                diffs.append((path + "." + str(k), "missing"))
            else:
                walk(x[k], y[k], path + "." + str(k), diffs)
    elif isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        if len(x) != len(y):
            diffs.append((path, "len"))
        for i, (p, q) in enumerate(zip(x, y)):
            walk(p, q, f"{path}[{i}]", diffs)
    elif x != y:
        diffs.append((path, f"{x!r} -> {y!r}"))


res = {}
for name, po, pf, newroot in a.pair:
    co = Config.fromfile(po, import_custom_modules=False)._cfg_dict.to_dict()
    cf = Config.fromfile(pf, import_custom_modules=False)._cfg_dict.to_dict()
    extra = sorted(set(cf) - set(co))
    for k in ("teacher_cache_root_eval", "teacher_loader_eval"):
        cf.pop(k, None)
    raw = []
    walk(co, cf, "", raw)
    oldroots = {d.split(" -> ")[0].strip("'") for _, d in raw if newroot in d}
    ok = all(newroot in d and d.split(" -> ")[1].strip("'") == newroot for _, d in raw)
    res[name] = dict(orig=po, fix=pf, new_top_level_keys=extra, changed=[p for p, _ in raw], changes=[d for _, d in raw],
                     only_cache_root_changed=ok and all(p.endswith("cache_root") for p, _ in raw), old_roots=sorted(oldroots))
    print(name, json.dumps(res[name], ensure_ascii=False), flush=True)
json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
print("PASS" if all(v["only_cache_root_changed"] for v in res.values()) else "FAIL")
