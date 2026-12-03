# 수정(2026-12-03): teacher_prompt_cf_student.py 출력 요약(새 파일).
#   복사 비율 = 표본마다 계획 끝점 거리 d(v) 를 (v × 계획 길이 T) 에 회귀한 기울기, 표본 부트스트랩 95 % CI.
#   경로: prompt(교사 프롬프트 속도, 직접 입력 = 실제값) / direct(직접 입력 속도, 교사 캐시 = 원 캐시).
#   함께: 'unavailable' 프롬프트에서의 끝점 거리 변화, 'prompt=true' 재생성 캐시가 원 캐시와 같은 계획을 내는지(재현).
import argparse
import collections
import json

import numpy as np


def horizon(key, n):
    if key.endswith("_2hz"):
        return n * 0.5
    if key.endswith("_5hz"):
        return n * 0.2
    if key.endswith("_10hz"):
        return n * 0.1
    raise ValueError(key)


def end_dist(traj):
    t = np.asarray(traj, float)
    while t.ndim > 2:        # (모드, T, 2) 이면 첫 모드(최종 선택은 학생 출력 순서 그대로) — 키 설명 참고
        t = t[0]
    return float(np.linalg.norm(t[-1, :2])), t.shape[0]


def boot(v, n=4000, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return dict(mean=round(float(v.mean()), 4), ci95=[round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)], n=len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--key", required=True)
    a = ap.parse_args()
    R = collections.defaultdict(dict)
    for line in open(a.rows):
        r = json.loads(line)
        if a.key in r:
            R[r["n"]][r["cond"]] = (r, end_dist(r[a.key]))
    out = dict(key=a.key)
    for path, pref in (("prompt", "prompt="), ("direct", "direct=")):
        slopes, vs = [], None
        for n, c in R.items():
            pts = [(float(k[len(pref):]), d) for k, (_, (d, T)) in c.items() if k.startswith(pref) and k[len(pref):].replace(".", "").isdigit()]
            if len(pts) < 3:
                continue
            T = horizon(a.key, next(iter(c.values()))[1][1])
            x = np.array([p[0] for p in pts]) * T
            y = np.array([p[1] for p in pts])
            slopes.append(np.polyfit(x, y, 1)[0])
        if slopes:
            out[f"{path}_copy_ratio"] = boot(slopes)
    dun, rep, vt = [], [], []
    for n, c in R.items():
        if "prompt=unavailable" in c and "cache" in c:
            dun.append(c["prompt=unavailable"][1][0] - c["cache"][1][0])
        if "prompt=true" in c and "cache" in c:
            rep.append(abs(c["prompt=true"][1][0] - c["cache"][1][0]))
        if "cache" in c:
            vt.append((c["cache"][0]["v_true"], c["cache"][1][0]))
    if dun:
        out["unavailable_minus_cache_end_m"] = boot(dun)
    if rep:
        out["true_regen_vs_cache_abs_end_m_max"] = round(float(max(rep)), 4)
    if vt:
        v, d = np.array(vt).T
        out["cache_end_vs_vtrue_slope"] = round(float(np.polyfit(v * horizon(a.key, next(iter(R[0].values()))[1][1]), d, 1)[0]), 4)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
