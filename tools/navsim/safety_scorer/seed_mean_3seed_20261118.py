# 수정(2026-11-18): 새 파일 — 안전 가중 GRPO(필터 없음 / + 안전 필터) navtest·navhard EPDMS 의 시드별 값과 평균(3 시드). 기존 소스 무수정, 읽기 전용.
"""docs/results_consolidated_20261117.md §2.2·2.3 표와 같은 출처를 읽는다.
  navtest: <eval-root>/full_s{s}[_safetyfilter]/epdms/*.csv 의 token == 'average_all_frames' 행(공식 navsim v2 채점기, 0–1 → ×100).
  navhard: <eval-root>/full_s{s}_navhard[_safetyfilter]/epdms/navhard_epdms.txt 의
           'EPDMS navhard two-stage (combined) = X  (stage one A, stage two B)' 줄(= CSV 의 extended_pdm_score_combined, navhard_pred_tools.py csv 출력).
산출(--out-prefix): <prefix>.json(시드별·평균·표본 표준편차(ddof=1)), <prefix>.md(표).
--alias 2=1 : 스모크 전용 — 시드 2 폴더 대신 시드 1 폴더를 읽어 파서만 시험한다(산출 파일에 alias 를 기록).
사용: python tools/navsim/safety_scorer/seed_mean_3seed_20261118.py --eval-root evaluation/grpo_navsim_safe_20261116 --seeds 0 1 2 --out-prefix <dir>/three_seed_mean
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics

NAVTEST_COLS = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance",
                "ego_progress", "time_to_collision_within_bound", "lane_keeping", "history_comfort", "two_frame_extended_comfort", "score"]
SHORT = dict(no_at_fault_collisions="NC", drivable_area_compliance="DAC", driving_direction_compliance="DDC", traffic_light_compliance="TLC",
             ego_progress="EP", time_to_collision_within_bound="TTC", lane_keeping="LK", history_comfort="HC",
             two_frame_extended_comfort="EC", score="EPDMS")
NAVHARD_RE = re.compile(r"EPDMS navhard two-stage \(combined\) = ([0-9.]+)\s+\(stage one ([0-9.]+), stage two ([0-9.]+)\)")


def navtest(d):
    csvs = sorted(glob.glob(os.path.join(d, "epdms", "*.csv")))
    if len(csvs) != 1:
        raise SystemExit(f"{d}/epdms: CSV 가 정확히 1 개가 아니다({len(csvs)}) — 어느 채점인지 모호")
    with open(csvs[0]) as f:
        rows = [r for r in csv.DictReader(f) if r["token"] == "average_all_frames"]
    if len(rows) != 1:
        raise SystemExit(f"{csvs[0]}: average_all_frames 행 {len(rows)} 개")
    return dict(source=csvs[0], **{SHORT[c]: 100.0 * float(rows[0][c]) for c in NAVTEST_COLS})


def navhard(d):
    # navhard_epdms.txt(채점 스크립트의 유효성 검사 'OK:' 통과 기록)가 있어야 하고, 값은 같은 폴더 CSV 의 집계 행 score 를 전체 정밀도로 읽는다
    #   (txt 는 소수 4 자리라 평균 반올림이 달라질 수 있다 — 예: 시드 0·1 + 필터 31.615 vs 31.62). 두 값이 4 자리에서 같은지 단언.
    p = os.path.join(d, "epdms", "navhard_epdms.txt")
    lines = open(p).read().splitlines()
    m = [x for x in (NAVHARD_RE.search(l) for l in lines) if x]
    if len(m) != 1 or not any(l.startswith("OK: navhard") for l in lines):
        raise SystemExit(f"{p}: 유효성 OK 줄 또는 EPDMS 합산 줄이 정확히 1 개가 아니다")
    csvs = sorted(glob.glob(os.path.join(d, "epdms", "*.csv")))
    if len(csvs) != 1:
        raise SystemExit(f"{d}/epdms: CSV 가 정확히 1 개가 아니다({len(csvs)})")
    with open(csvs[0]) as f:
        agg = {r["token"]: float(r["score"]) for r in csv.DictReader(f)
               if r["token"] in ("extended_pdm_score_stage_one", "extended_pdm_score_stage_two", "extended_pdm_score_combined")}
    v = dict(EPDMS=agg["extended_pdm_score_combined"], stage_one=agg["extended_pdm_score_stage_one"], stage_two=agg["extended_pdm_score_stage_two"])
    for k, g in (("EPDMS", 1), ("stage_one", 2), ("stage_two", 3)):
        assert f"{v[k]:.4f}" == m[0].group(g), (p, k, v[k], m[0].group(g))
    return dict(source=csvs[0], **{k: 100.0 * x for k, x in v.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-root", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--alias", nargs="*", default=[], help="스모크 전용 s=t: 시드 s 대신 시드 t 폴더")
    a = ap.parse_args()
    alias = {int(k): int(v) for k, v in (x.split("=") for x in a.alias)}
    kinds = [("navtest", "GRPO", "full_s{}", navtest), ("navtest", "GRPO+filter", "full_s{}_safetyfilter", navtest),
             ("navhard", "GRPO", "full_s{}_navhard", navhard), ("navhard", "GRPO+filter", "full_s{}_navhard_safetyfilter", navhard)]
    out = dict(seeds=a.seeds, alias=alias, eval_root=os.path.abspath(a.eval_root), table={})
    md = [f"# 안전 가중 GRPO 시드 {', '.join(map(str, a.seeds))} 평균 (0–100)", ""]
    if alias:
        md += [f"**스모크: alias {alias} — 실제 값 아님**", ""]
    for split, model, pat, fn in kinds:
        per = {s: fn(os.path.join(a.eval_root, pat.format(alias.get(s, s)))) for s in a.seeds}
        keys = [k for k in per[a.seeds[0]] if k != "source"]
        mean = {k: statistics.fmean(per[s][k] for s in a.seeds) for k in keys}
        sd = {k: (statistics.stdev([per[s][k] for s in a.seeds]) if len(a.seeds) > 1 else 0.0) for k in keys}
        out["table"][f"{split}/{model}"] = dict(per_seed={str(s): per[s] for s in a.seeds}, mean=mean, sd_ddof1=sd)
        md += [f"## {split} — {model}", "", "| 시드 | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
        md += [f"| {s} | " + " | ".join(f"{per[s][k]:.2f}" for k in keys) + " |" for s in a.seeds]
        md += ["| **평균** | " + " | ".join(f"**{mean[k]:.2f}**" for k in keys) + " |",
               "| 표준편차(ddof 1) | " + " | ".join(f"{sd[k]:.2f}" for k in keys) + " |", ""]
        md += [f"- 근거 시드 {s}: `{per[s]['source']}`" for s in a.seeds] + [""]
    d = os.path.dirname(os.path.abspath(a.out_prefix))
    os.makedirs(d, exist_ok=True)
    json.dump(out, open(a.out_prefix + ".json", "w"), indent=1, ensure_ascii=False)
    open(a.out_prefix + ".md", "w").write("\n".join(md))
    for k, v in out["table"].items():
        print(f"{k}: " + " ".join(f"s{s}={v['per_seed'][str(s)]['EPDMS']:.2f}" for s in a.seeds) + f" 평균={v['mean']['EPDMS']:.2f}")


if __name__ == "__main__":
    main()
