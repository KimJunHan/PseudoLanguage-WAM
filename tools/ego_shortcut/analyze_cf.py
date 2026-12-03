# 수정(2026-12-03): 반사실 결과 요약(새 파일). nusc_cf.py / b2d_cf.py 출력 jsonl → 민감도·분산 분해·L2.
import json, sys
import numpy as np


def end(x):
    return float(np.linalg.norm(np.asarray(x)[-1])) if x is not None else np.nan


def r2(x, y):
    x, y = np.asarray(x), np.asarray(y)
    A = np.stack([x, np.ones_like(x)], 1)
    res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return 1 - res.var() / y.var()


def boot_ci(v, n=2000, seed=0):
    v = np.asarray(v); rng = np.random.default_rng(seed)
    m = [rng.choice(v, len(v)).mean() for _ in range(n)]
    return float(np.mean(v)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def anova(D):
    """D: (frames, speeds) → (속도 몫, 장면 몫, 상호작용 몫) 제곱합 비율."""
    g = D.mean(); F, S = D.shape
    ss_t = ((D - g) ** 2).sum()
    ss_s = F * ((D.mean(0) - g) ** 2).sum()
    ss_f = S * ((D.mean(1) - g) ** 2).sum()
    return ss_s / ss_t, ss_f / ss_t, 1 - (ss_s + ss_f) / ss_t


def nusc(path):
    R = [json.loads(l) for l in open(path)]
    by = {}
    for r in R:
        by.setdefault(r["n"], {})[r["cond"]] = r
    fr = [v for v in by.values() if all(c in v for c in ("cache", "v_true", "unavail", "v=0", "v=10"))]
    sp = [0, 1, 3, 6, 10]
    out = dict(n_frames=len(fr))
    for who, key in (("student", "plan"), ("teacher_action", "teacher_act")):
        D = np.array([[end(f[f"v={s:g}"][key]) for s in sp] for f in fr])
        slopes = [np.polyfit(3 * np.array(sp, float), d, 1)[0] for d in D]
        out[who] = dict(copy_ratio=boot_ci(slopes), anova_speed_scene_inter=anova(D),
                        end_by_speed_mean=D.mean(0).round(2).tolist())
    gt_end = np.array([end(f["cache"]["gt"]) for f in fr]); v0 = np.array([f["cache"]["v_true"] for f in fr])
    out["r2_on_vtrue"] = dict(gt=r2(v0, gt_end), student_cache=r2(v0, [end(f["cache"]["plan"]) for f in fr]),
                             student_unavail=r2(v0, [end(f["unavail"]["plan"]) for f in fr]))

    def l2(f, c):
        return float(np.linalg.norm(np.asarray(f[c]["plan"]) - np.asarray(f[c]["gt"]), axis=1).mean())
    out["L2"] = {c: boot_ci([l2(f, c) for f in fr]) for c in ("cache", "v_true", "unavail")}
    out["L2_teacher_act"] = {c: boot_ci([float(np.linalg.norm(np.asarray(f[c]["teacher_act"]) - np.asarray(f[c]["gt"]), axis=1).mean())
                                         for f in fr if f[c]["teacher_act"] is not None]) for c in ("v_true", "unavail")}
    mv = [f for f in fr if f["cache"]["v_true"] > 3 and end(f["cache"]["gt"]) > 9]
    out["moving_frames_prompt1"] = dict(n=len(mv), gt_end=float(np.mean([end(f["cache"]["gt"]) for f in mv])) if mv else None,
                                        plan_end_vtrue=float(np.mean([end(f["v_true"]["plan"]) for f in mv])) if mv else None,
                                        plan_end_v1=float(np.mean([end(f["v=1"]["plan"]) for f in mv])) if mv else None,
                                        teacher_end_v1=float(np.mean([end(f["v=1"]["teacher_act"]) for f in mv])) if mv else None,
                                        plan_end_unavail=float(np.mean([end(f["unavail"]["plan"]) for f in mv])) if mv else None)
    st = [f for f in fr if f["cache"]["v_true"] < 0.2 and end(f["cache"]["gt"]) < 0.5]
    out["stopped_frames"] = dict(n=len(st), plan_end_unavail=float(np.mean([end(f["unavail"]["plan"]) for f in st])) if st else None,
                                 plan_end_vtrue=float(np.mean([end(f["v_true"]["plan"]) for f in st])) if st else None)
    out["cache_vs_online_vtrue_end_absdiff"] = boot_ci([abs(end(f["cache"]["plan"]) - end(f["v_true"]["plan"])) for f in fr])
    return out


def b2d(path, key="plan_temp_2hz"):
    R = [json.loads(l) for l in open(path)]
    by = {}
    for r in R:
        by.setdefault(r["n"], {})[r["cond"]] = r
    sp = [0, 1, 3, 6, 10]
    fr = [v for v in by.values() if all(f"v={s:g}" in v for s in sp)]
    out = dict(n_frames=len(fr))
    for k, T in (("plan_temp_2hz", 3.0), ("plan_speed_5hz", 1.2)):
        D = np.array([[end(f[f"v={s:g}"][k]) for s in sp] for f in fr])
        slopes = [np.polyfit(T * np.array(sp, float), d, 1)[0] for d in D]
        out[k] = dict(copy_ratio=boot_ci(slopes), anova_speed_scene_inter=anova(D), end_by_speed_mean=D.mean(0).round(2).tolist())
    return out


if __name__ == "__main__":
    kind, path = sys.argv[1], sys.argv[2]
    print(json.dumps(nusc(path) if kind == "nusc" else b2d(path), indent=1))
