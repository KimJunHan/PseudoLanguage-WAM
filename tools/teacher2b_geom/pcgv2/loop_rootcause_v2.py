# 수정(2026-11-26): tools/teacher2b_geom/loop_rootcause.py 의 사본 — v2 파서만 바꿈(보고 전용 진단; v2 는 u 순서라 깊이 사슬 지표는 참고값).
# 수정(2026-11-26): 사용자 지시 "기존 2B 교사로 3D 기하 개선 방안 모색" — 새 파일. 관문 A: 2B PCG 반복 생성 근본 원인(CPU, 기존 생성만).
"""docs/teacher2b_geometry_options_20261126.md §2 관문 A. 사용: python tools/teacher2b_geom/loop_rootcause.py [--gen ...] --out ..."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]  # 수정: 사본 위치가 한 단계 깊음
sys.path.insert(0, str(ROOT / "tools/teacher_geom_pilot"))
sys.path.insert(0, str(ROOT / "tools/teacher2b_geom/pcgv2"))
import pcg_common_v2 as P  # noqa: E402  # 수정(2026-11-26): v2 형식 파서(첫 줄 n=K 는 형식 오류로 세지 않음)

C_TOL, D_REL = 40, 0.30


def match_lines(gen, gt):
    """줄 순서대로 탐욕 1:1. 반환 각 생성 줄의 짝 정답 번호(없으면 -1)."""
    used = set(); out = []
    for o in gen:
        best, bd = -1, 1e9
        for j, g in enumerate(gt):
            if j in used or g["cls"] != o["cls"]:
                continue
            dc = np.hypot(o["c"][0] - g["c"][0], o["c"][1] - g["c"][1])
            if dc <= C_TOL and abs(o["d"] - g["d"]) <= D_REL * max(g["d"], 1.0) and dc < bd:
                best, bd = j, dc
        if best >= 0:
            used.add(best)
        out.append(best)
    return out


def raw_lines(text):
    return [] if text.strip() == "none" else text.strip().split("\n")


def _nf(fn, x, *a):   # 수정(2026-11-26): 반복 행이 0 개면(형식 개선의 목표) 통계는 None — 빈 배열 예외로 진단 전체가 죽지 않게
    x = list(x)
    return float(fn(x, *a)) if len(x) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="results/teacher_geom_pilot_20261125/q2b/gen_eval.jsonl")
    ap.add_argument("--eval_rows", default="results/teacher_geom_pilot_20261125/data/eval_trainsubB.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    E = {(r["token"], r["cam"]): r for r in map(json.loads, open(ROOT / a.eval_rows))}
    G = [json.loads(l) for l in open(ROOT / a.gen)]
    assert len(G) == len(E) and all((g["token"], g["cam"]) in E for g in G)
    rows = []
    for g in G:
        e = E[(g["token"], g["cam"])]
        gt, _ = P.parse_answer(e["answer"])
        gen, bad = P.parse_answer(g["gen_text"])
        lines = raw_lines(g["gen_text"])
        m = match_lines(gen, gt)
        prog = np.cumsum([x >= 0 for x in m]) if m else np.zeros(0)
        last_new = int(np.max(np.where(np.array(m) >= 0)[0])) if any(x >= 0 for x in m) else -1
        k0 = last_new + 1
        rows.append(dict(tok=g["token"], cam=g["cam"], hit=bool(g["hit_max"]), n_gt=len(gt), n_gen=len(gen), n_lines=len(lines),
                         bad=bad, n_match=int(prog[-1]) if len(prog) else 0, k0=k0, gen=gen, gt=gt, m=m))
    out = {}
    hit = [r for r in rows if r["hit"]]; ok = [r for r in rows if not r["hit"]]
    out["n_rows"] = len(rows); out["n_hit"] = len(hit)
    # (가)/(나)
    frac = np.array([r["n_match"] / max(r["n_gt"], 1) for r in hit])
    out["hit_stop_failure_frac"] = _nf(np.mean, frac >= 0.8)
    out["hit_lost_place_frac"] = _nf(np.mean, frac < 0.8)
    out["hit_listed_frac_median"] = _nf(np.median, frac)
    out["hit_listed_frac_hist"] = np.histogram(frac, bins=[0, .2, .4, .6, .8, 1.0001])[0].tolist()
    out["hit_n_gt_zero"] = int(sum(r["n_gt"] == 0 for r in hit))
    out["hit_k0_over_ngt_median"] = _nf(np.median, [r["k0"] / max(r["n_gt"], 1) for r in hit])
    # 반복 줄 구조(k0 이후, 파싱된 줄 기준)
    same_cls, dc_step, dd_pos, reemit = [], [], [], []
    for r in hit:
        gl = r["gen"]
        for k in range(max(r["k0"], 1), len(gl)):
            p, q = gl[k - 1], gl[k]
            same_cls.append(p["cls"] == q["cls"])
            dc_step.append(np.hypot(q["c"][0] - p["c"][0], q["c"][1] - p["c"][1]))
            dd_pos.append(q["d"] >= p["d"])
            reemit.append(any(np.hypot(q["c"][0] - x["c"][0], q["c"][1] - x["c"][1]) <= C_TOL and x["cls"] == q["cls"] for x in gl[:r["k0"]]))
    out["loop_lines"] = len(same_cls)
    out["loop_same_cls_as_prev"] = _nf(np.mean, same_cls); out["loop_c_step_median"] = _nf(np.median, dc_step)
    out["loop_c_step_p90"] = _nf(np.percentile, dc_step, 90)
    out["loop_depth_nondecreasing"] = _nf(np.mean, dd_pos); out["loop_reemit_earlier_listed"] = _nf(np.mean, reemit)
    # 반복 형태: 마지막 50 줄의 고유 (cls,c,d) 비율, 깊이 범위
    tails = []
    for r in hit:
        t = r["gen"][-50:]
        if t:
            tails.append(dict(uniq=len({(o["cls"], o["c"], o["d"]) for o in t}) / len(t), dspan=max(o["d"] for o in t) - min(o["d"] for o in t),
                              cls=Counter(o["cls"] for o in t).most_common(1)[0][0], dmax=max(o["d"] for o in t)))
    out["tail_unique_frac_median"] = _nf(np.median, [t["uniq"] for t in tails])
    out["tail_depth_span_median"] = _nf(np.median, [t["dspan"] for t in tails])
    out["tail_depth_max_median"] = _nf(np.median, [t["dmax"] for t in tails])
    out["tail_class"] = dict(Counter(t["cls"] for t in tails).most_common())
    out["bad_lines_hit"] = int(sum(r["bad"] for r in hit)); out["bad_lines_ok"] = int(sum(r["bad"] for r in ok))
    # 유발 요인
    bins = [0, 1, 3, 6, 10, 15, 20, 30, 100]
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        b = int(np.digitize(r["n_gt"], bins)) - 1
        by[f"{bins[b]}-{bins[b + 1] - 1}"][0] += 1; by[f"{bins[b]}-{bins[b + 1] - 1}"][1] += int(r["hit"])
    out["hit_rate_by_ngt"] = {k: dict(n=v[0], hit_rate=v[1] / v[0]) for k, v in sorted(by.items(), key=lambda kv: int(kv[0].split('-')[0]))}
    bc = defaultdict(lambda: [0, 0])
    for r in rows:
        bc[r["cam"]][0] += 1; bc[r["cam"]][1] += int(r["hit"])
    out["hit_rate_by_cam"] = {k: dict(n=v[0], hit_rate=v[1] / v[0], mean_ngt=float(np.mean([x["n_gt"] for x in rows if x["cam"] == k]))) for k, v in bc.items()}
    # 같은 클래스 최대 개수 효과(정답 물체 수 10–19 행 안에서)
    mid = [r for r in rows if 10 <= r["n_gt"] < 20]
    def maxcls(r):
        return max(Counter(o["cls"] for o in r["gt"]).values()) if r["gt"] else 0
    for lo, hi in ((0, 5), (5, 10), (10, 100)):
        s = [r for r in mid if lo <= maxcls(r) < hi]
        out[f"hit_rate_ngt10-19_maxsamecls_{lo}-{hi - 1}"] = dict(n=len(s), hit_rate=float(np.mean([r["hit"] for r in s])) if s else None)
    # 깊이 동률: k0 번째 정답(깊이 순) 과 k0-1 번째 의 깊이 차 — 반복 행 vs 반복 없는 행(같은 순번 k = k0 를 무작위 비교 대신 모든 순번)
    def gaps(r, k):
        gt = r["gt"]
        return abs(gt[k]["d"] - gt[k - 1]["d"]) if 1 <= k < len(gt) else None
    g_hit = [gaps(r, r["k0"]) for r in hit if r["n_match"] < r["n_gt"]]
    g_hit = [x for x in g_hit if x is not None]
    g_ok = [abs(r["gt"][k]["d"] - r["gt"][k - 1]["d"]) for r in ok if r["n_gt"] >= 10 for k in range(1, r["n_gt"])]
    out["tie_at_loop_onset_frac_lt1m"] = float(np.mean(np.array(g_hit) < 1.0)) if g_hit else None
    out["tie_nonloop_dense_frac_lt1m"] = float(np.mean(np.array(g_ok) < 1.0))
    out["tie_n"] = [len(g_hit), len(g_ok)]
    # 정답 순서 국소성(정답 ≥ 2 행): 연속 두 줄 영상 거리
    def seqdist(objs):
        return [np.hypot(objs[i]["c"][0] - objs[i - 1]["c"][0], objs[i]["c"][1] - objs[i - 1]["c"][1]) for i in range(1, len(objs))]
    dep, uord = [], []
    for r in rows:
        if r["n_gt"] >= 2:
            dep += seqdist(r["gt"]); uord += seqdist(sorted(r["gt"], key=lambda o: (o["c"][0], o["d"])))
    out["order_step_c_median_depth_order"] = float(np.median(dep)); out["order_step_c_median_u_order"] = float(np.median(uord))
    # 반복 없는 행: 개수 오차·깊이 구간별 줄 정밀도(줄 ↔ 정답, 같은 짝 규칙)
    ok_ng = [r for r in ok if r["n_gt"] > 0 or r["n_gen"] > 0]
    out["ok_count_err_mean"] = float(np.mean([r["n_gen"] - r["n_gt"] for r in ok_ng]))
    out["ok_count_exact_frac"] = float(np.mean([r["n_gen"] == r["n_gt"] for r in ok_ng]))
    out["ok_over_frac"] = float(np.mean([r["n_gen"] > r["n_gt"] for r in ok_ng])); out["ok_under_frac"] = float(np.mean([r["n_gen"] < r["n_gt"] for r in ok_ng]))
    pb = defaultdict(lambda: [0, 0]); rb = defaultdict(lambda: [0, 0])
    for r in ok:
        for o, j in zip(r["gen"], r["m"]):
            b = "0-15" if o["d"] < 15 else ("15-30" if o["d"] < 30 else "30+")
            pb[b][0] += 1; pb[b][1] += int(j >= 0)
        mm = set(j for j in r["m"] if j >= 0)
        for j, g in enumerate(r["gt"]):
            b = "0-15" if g["d"] < 15 else ("15-30" if g["d"] < 30 else "30+")
            rb[b][0] += 1; rb[b][1] += int(j in mm)
    out["ok_line_precision_by_depth"] = {k: dict(n=v[0], prec=v[1] / max(v[0], 1)) for k, v in sorted(pb.items())}
    out["ok_line_recall_by_depth"] = {k: dict(n=v[0], rec=v[1] / max(v[0], 1)) for k, v in sorted(rb.items())}
    # 반복 없는 행의 깊이 순서 위반(생성 줄 깊이가 감소한 비율)
    out["ok_depth_order_violation"] = float(np.mean([r["gen"][k]["d"] < r["gen"][k - 1]["d"] for r in ok for k in range(1, len(r["gen"]))]))
    # ---- 수정(2026-11-26): 독립 검토 반영 v2 판정(A1–A4) ----
    from scipy.optimize import linear_sum_assignment

    def dup(o, x):
        return o["cls"] == x["cls"] and np.hypot(o["c"][0] - x["c"][0], o["c"][1] - x["c"][1]) <= C_TOL and abs(o["d"] - x["d"]) <= D_REL * max(x["d"], 1.0)

    def onset_struct(gl):
        """첫 재방출 줄(앞 줄 어느 것과 같은 클래스·c ≤ 40·깊이 30 % 안) 번호. 없으면 len."""
        for k in range(1, len(gl)):
            if any(dup(gl[k], x) for x in gl[:k]):
                return k
        return len(gl)

    def onset_chain(gl, step=15):
        """GT 없는 반복 시작: 끝까지 이어지는 '같은 클래스·c 이동 ≤ step·깊이 비감소' 사슬의 첫 줄.
        (재방출 기준은 정답 목록 자체에서도 밀집 행의 68 % 가 걸려 판별력이 없어 이것을 주 기준으로 쓴다.)"""
        k = len(gl) - 1
        while k >= 1 and gl[k]["cls"] == gl[k - 1]["cls"] and gl[k]["d"] >= gl[k - 1]["d"] and \
                np.hypot(gl[k]["c"][0] - gl[k - 1]["c"][0], gl[k]["c"][1] - gl[k - 1]["c"][1]) <= step:
            k -= 1
        return k

    def hung_recall(gen, gt):
        if not gen or not gt:
            return 0
        C = np.full((len(gen), len(gt)), 1e6)
        for i, o in enumerate(gen):
            for j, g in enumerate(gt):
                if o["cls"] == g["cls"]:
                    dc = np.hypot(o["c"][0] - g["c"][0], o["c"][1] - g["c"][1])
                    if dc <= C_TOL and abs(o["d"] - g["d"]) <= D_REL * max(g["d"], 1.0):
                        C[i, j] = dc
        ri, ci = linear_sum_assignment(C)
        return int((C[ri, ci] < 1e6).sum())
    v2 = {}
    nz = [r for r in hit if r["n_gt"] > 0]
    v2["hit_n_gt_zero_category_da"] = len(hit) - len(nz)
    ks, km, cnt_ok, rec_pre = [], [], [], []
    # 반복 없는 행의 n_gt 구간별 평균 재현율(헝가리안) — 보정 문턱
    bins = [1, 3, 6, 10, 15, 20, 30, 1000]
    def bidx(n):
        return int(np.digitize(n, bins)) - 1
    ok_rec = defaultdict(list)
    for r in ok:
        if r["n_gt"] > 0:
            ok_rec[bidx(r["n_gt"])].append(hung_recall(r["gen"], r["gt"]) / r["n_gt"])
    ok_rec_m = {k: float(np.mean(v)) for k, v in ok_rec.items()}
    cal = []
    for r in nz:
        k = onset_chain(r["gen"]); ks.append(k); km.append(r["k0"])
        pre = r["gen"][:k]
        cnt_ok.append(len(pre) >= 0.8 * r["n_gt"])
        rr = hung_recall(pre, r["gt"]) / r["n_gt"]; rec_pre.append(rr)
        cal.append(rr >= 0.8 * ok_rec_m.get(bidx(r["n_gt"]), 1.0))
    v2["onset_chain_vs_match_agree_within2"] = float(np.mean(np.abs(np.array(ks) - np.array(km)) <= 2))
    v2["onset_chain_median"] = float(np.median(ks))
    v2["onset_chain_tail_len_median"] = float(np.median([len(r["gen"]) - k for r, k in zip(nz, ks)]))
    # 거짓 시작 점검: 정답 목록(정답 ≥ 6 행)과 반복 없는 생성 행에서 끝 사슬 길이 ≥ 5 인 비율
    v2["chain_ge5_rate_in_gt_lists"] = float(np.mean([len(r["gt"]) - onset_chain(r["gt"]) >= 5 for r in rows if r["n_gt"] >= 6]))
    v2["chain_ge5_rate_in_nonloop_gen"] = float(np.mean([len(r["gen"]) - onset_chain(r["gen"]) >= 5 for r in ok if r["n_gen"] >= 6]))
    v2["reemit_onset_false_rate_in_gt_lists"] = float(np.mean([onset_struct(r["gt"]) < len(r["gt"]) for r in rows if r["n_gt"] >= 6])); v2["onset_match_median"] = float(np.median(km))
    v2["primary_count_rule_stop_failure_frac"] = float(np.mean(cnt_ok))       # (가) = 반복 전 고유 줄 수 ≥ 0.8·n_gt
    v2["secondary_calibrated_recall_stop_failure_frac"] = float(np.mean(cal))  # (가) = 반복 전 재현율 ≥ 0.8 × 같은 n_gt 구간 반복 없는 행 평균
    v2["prefix_recall_hungarian_median"] = float(np.median(rec_pre))
    v2["nonloop_recall_by_ngt_bin"] = {f"{bins[k]}-{bins[k + 1] - 1}": v for k, v in sorted(ok_rec_m.items())}
    # 깊이 동률(A4): 반복 시작 시점 처음으로 아직 안 짝지어진 정답(깊이 순)과 그 앞 정답의 깊이 차, n_gt 구간 맞춘 비교
    tie_h, tie_o = defaultdict(list), defaultdict(list)
    for r, k in zip(nz, ks):
        mm = set(j for j in match_lines(r["gen"][:k], r["gt"]) if j >= 0)
        un = [j for j in range(r["n_gt"]) if j not in mm]
        if un and un[0] >= 1:
            tie_h[bidx(r["n_gt"])].append(abs(r["gt"][un[0]]["d"] - r["gt"][un[0] - 1]["d"]) < 1.0)
    for r in ok:
        for j in range(1, r["n_gt"]):
            tie_o[bidx(r["n_gt"])].append(abs(r["gt"][j]["d"] - r["gt"][j - 1]["d"]) < 1.0)
    w = {b: len(v) for b, v in tie_h.items()}
    th = sum(np.mean(tie_h[b]) * w[b] for b in w) / max(sum(w.values()), 1)
    to = sum(np.mean(tie_o[b]) * w[b] for b in w if tie_o[b]) / max(sum(w[b] for b in w if tie_o[b]), 1)
    v2["tie_onset_frac_lt1m"] = float(th); v2["tie_nonloop_reweighted_frac_lt1m"] = float(to)
    v2["tie_cause_flag"] = bool(th >= 2 * to)
    f = v2["primary_count_rule_stop_failure_frac"]
    v2["prescription"] = ("혼합 — 개수 먼저 + 국소 순서" if 0.4 <= f <= 0.6 else
                          ("개수 먼저(n=K 첫 줄)" if f > 0.6 else "국소 순서(u 순 래스터) + 개수 먼저"))
    out["v2"] = v2
    # (v1 처방 판정 — 검토 전 규칙, 보고만)
    if not hit:   # 수정(2026-11-26): 반복 행 없음
        rx = "반복 없음"
    elif out["hit_stop_failure_frac"] >= 0.5:
        rx = "개수 먼저(n=K 첫 줄)"
    elif out["hit_lost_place_frac"] >= 0.5:
        rx = "국소 순서(u 순 래스터) + 개수 먼저"
    else:
        rx = "혼합 — 둘 다"
    out["prescription"] = rx
    out["tie_cause_flag"] = bool(out["tie_at_loop_onset_frac_lt1m"] is not None and out["tie_at_loop_onset_frac_lt1m"] >= 2 * out["tie_nonloop_dense_frac_lt1m"])
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
