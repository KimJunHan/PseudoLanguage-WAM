# 수정(2026-12-01): 새 파일 — nusc_motion_attr.py 산출(motion_attr_{track,det}.json)을 3 시드 평균 ± 표준편차 표 조각과 청색 그림으로.
#   표 조각: results/eval_breakdown_20261201/tables_motion_attr.md (블록 nusc_motion_attr)
#   그림: docs/figures/eval_20261201/nusc_motion_attr.{png,pdf} — make_figures_blue_20261201.py 와 같은 청색 배정
#   (LiDAR #4A90D9, 레이더 #A9C6EA, 언어 최종 #0B2E59), make_report.py 의 grouped()·save() 양식 그대로.
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_report as R
import matplotlib.pyplot as plt

R.COL.update({"LiDAR token": "#4A90D9", "Radar token": "#A9C6EA", "Language final": "#0B2E59"})
MODELS = [("LiDAR token", "lidar", "LiDAR 토큰"), ("Radar token", "radar", "레이더 토큰"), ("Language final", "lang_final", "언어 최종")]
GR = ("dynamic", "static")
OUT_MD = os.path.join(R.OUT_ROOT, "tables_motion_attr.md")


def get(pre, fname, fn):
    return R.ms(R.seeds(pre, fname, fn))


def main():
    T = {}
    for lab, pre, _ in MODELS:
        t = {"full": get(pre, "motion_attr_track.json", lambda d: d["full"]["amota_devkit"])}
        for g in GR:
            t[g] = get(pre, "motion_attr_track.json", lambda d, g=g: d["groups"][g]["amota"])
            for k, f in (("mAP", lambda r: r["mAP"]), ("NDS", lambda r: r["NDS"]), ("mAVE", lambda r: r["tp_errors"]["vel_err"])):
                t[f"det_attr_{k}_{g}"] = get(pre, "motion_attr_det.json", lambda d, g=g, f=f: f(d["groups"][g]))
                t[f"det_spd_{k}_{g}"] = get(pre, "det.json", lambda d, g=g, f=f: f(d["motion"][g]))
        T[lab] = t
    d0 = R.jl(os.path.join(R.NU, "lang_final_s0", "motion_attr_track.json"))
    cnt = {g: 0 for g in ("dynamic", "static", "unknown")}
    if d0:
        for k, n in d0["gt_counts"].items():
            cnt[k.split("|")[1]] += n
    L = ["<!-- nusc_motion_attr -->",
         f"추적 AMOTA(7 추적 클래스, 재연결 결과, GT 상자 수: 동적 {cnt['dynamic']:,} / 정적 {cnt['static']:,} / 미상 {cnt['unknown']:,}):", "",
         "| 모델 | 상태 | 전체 AMOTA(재현) | 동적 AMOTA | 정적 AMOTA | 근거 |", "|---|---|---|---|---|---|"]
    for lab, pre, kr in MODELS:
        t = T[lab]
        L.append(f"| {kr} | 적용 확정 | {R.fmt(t['full'])} | {R.fmt(t['dynamic'])} | {R.fmt(t['static'])} | "
                 f"`results/eval_breakdown_20261201/nusc/{pre}_s{{0,1,2}}/motion_attr_track.json` |")
    L += ["", "검출(보조) — 같은 모델, 두 기준 나란히(0.5 m/s 기준 = §1.3 사전 규칙, 공식 속성 기준 = §0.2):", "",
          "| 모델 | 그룹 | mAP (0.5 m/s) | mAP (속성) | NDS (0.5 m/s) | NDS (속성) | mAVE (0.5 m/s) | mAVE (속성) |",
          "|---|---|---|---|---|---|---|---|"]
    for lab, pre, kr in MODELS:
        t = T[lab]
        for g in GR:
            L.append(f"| {kr} | {g} | " + " | ".join(f"{R.fmt(t[f'det_spd_{k}_{g}'])} | {R.fmt(t[f'det_attr_{k}_{g}'])}"
                                                    for k in ("mAP", "NDS", "mAVE")) + " |")
    L.append("")
    L.append("근거: 0.5 m/s = `nusc/<모델>_s*/det.json`, 속성 = `nusc/<모델>_s*/motion_attr_det.json`(모두 `results/eval_breakdown_20261201/` 아래).")
    open(OUT_MD, "w").write("\n".join(L) + "\n")
    print("표:", OUT_MD)
    # 그림
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
    labs = [m[0] for m in MODELS]
    panels = [("AMOTA (tracking) ↑", lambda t, g: t[g]), ("Detection mAP ↑", lambda t, g: t[f"det_attr_mAP_{g}"]),
              ("NDS ↑", lambda t, g: t[f"det_attr_NDS_{g}"]), ("mAVE (m/s) ↓", lambda t, g: t[f"det_attr_mAVE_{g}"])]
    for ax, (title, fn) in zip(axs, panels):
        data = {lab: {g: (lambda x: None if x is None else (x[0], x[1]))(fn(T[lab], g)) for g in GR} for lab in labs}
        R.grouped(ax, list(GR), labs, data, title)
    R.figlegend(fig, axs[0])
    fig.suptitle("nuScenes val, dynamic vs static by official nuScenes attributes (per-box, Waymo-style GT-only breakdown)",
                 fontsize=10, y=1.03)
    fig.tight_layout(); R.save(fig, "nusc_motion_attr")
    print("그림:", os.path.join(R.FIG, "nusc_motion_attr.{png,pdf}"))


if __name__ == "__main__":
    main()
