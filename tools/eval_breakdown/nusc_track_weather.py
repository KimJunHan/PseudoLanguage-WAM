# 수정(2026-12-01): 새 파일 — nuScenes 추적 AMOTA 를 날씨(Day/Rain/Night) 별로 계산.
#   devkit TrackingEval(tracking_nips_2019) 를 그대로 만들고(적재·필터·create_tracks 동일), tracks_gt/tracks_pred 를
#   장면 단위로 나눈 뒤 같은 evaluate() 를 부른다. 날씨는 장면 단위 속성이라 장면 부분집합 = 추적 연속성을 깨지 않는다.
#   전체 집합 AMOTA 가 기존 tracking/metrics_summary.json(재연결 = results_nusc_tracking_relink.json) 과 같은지 먼저 확인.
#   AMOTA = 부분집합에 GT 가 있는 클래스 평균(devkit TrackingMetrics 와 같은 nan 규칙: GT 없으면 nan → 평균에서 빠짐, 기록).
#   사용: CUDA_VISIBLE_DEVICES="" python tools/eval_breakdown/nusc_track_weather.py <모델> [...]
import argparse, copy, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT_ROOT, NUSC_WEATHERS, NUSC_MODELS

TOK_F = os.path.join(OUT_ROOT, "nusc", "val_sample_weather.json")


def summarize(metrics, cfg):
    s = metrics.serialize()
    per = s["label_metrics"]["amota"]
    cls_valid = [c for c in cfg.class_names if per.get(c) is not None and not np.isnan(per[c])]
    return {"amota": float(np.mean([per[c] for c in cls_valid])) if cls_valid else None,
            "amotp": s.get("amotp"), "amota_devkit": s.get("amota"),
            "per_class_amota": {c: (None if per.get(c) is None or np.isnan(per[c]) else float(per[c])) for c in cfg.class_names},
            "classes_without_gt": [c for c in cfg.class_names if c not in cls_valid]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+")
    ap.add_argument("--which", default="relink", choices=["relink", "raw"])
    a = ap.parse_args()
    os.chdir(ROOT)
    # 수정(2026-12-01): models/loader/nuscenes/dataset.py 와 같은 이름 복원(motmetrics 1.1.3 의 collections.Iterable, Py3.10 에서 제거됨)
    import collections, collections.abc
    for _n in ("Iterable", "Mapping", "Sequence", "Callable"):
        if not hasattr(collections, _n):
            setattr(collections, _n, getattr(collections.abc, _n))
    from nuscenes.eval.tracking.evaluate import TrackingEval
    from nuscenes.eval.common.config import config_factory
    W = json.load(open(TOK_F))
    scene_w = {v["scene"]: v["weather"] for v in W.values()}
    for name in a.models:
        ed = NUSC_MODELS[name]
        rf = os.path.join(ed, "results_nusc_tracking_relink.json" if a.which == "relink" else "results_nusc_tracking.json")
        refd = os.path.join(ed, "tracking" if a.which == "relink" else "tracking_raw")
        out_dir = os.path.join(OUT_ROOT, "nusc", name); os.makedirs(out_dir, exist_ok=True)
        outf = os.path.join(out_dir, f"track_weather_{a.which}.json")
        if os.path.exists(outf):
            print("[있음]", outf); continue
        if not os.path.exists(rf):
            json.dump({"model": name, "missing": rf}, open(outf + ".missing.json", "w"))
            print(f"[없음] {rf} — 이 모델은 추적 산출이 없다(계산 불가로 보고)"); continue
        t0 = time.time()
        cfg = config_factory("tracking_nips_2019")
        ev = TrackingEval(config=cfg, result_path=rf, eval_set="val", output_dir=os.path.join(out_dir, "_trk_tmp"),
                          nusc_version="v1.0-trainval", nusc_dataroot="data/nuscenes", verbose=False)
        full_gt, full_pr = ev.tracks_gt, ev.tracks_pred
        m, _ = ev.evaluate()
        full = summarize(m, cfg)
        ref = json.load(open(os.path.join(refd, "metrics_summary.json")))
        res = {"model": name, "src": rf, "full": full, "repro": {"amota": full["amota_devkit"], "ref": ref["amota"]}}
        if abs(full["amota_devkit"] - ref["amota"]) > 1e-6:
            json.dump(res, open(outf + ".repro_fail.json", "w"), indent=1)
            raise SystemExit(f"[재현 실패] {name} {full['amota_devkit']} vs {ref['amota']}")
        print(f"[재현] {name} AMOTA {full['amota_devkit']:.4f}=={ref['amota']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        res["weather"] = {}
        for w in NUSC_WEATHERS:
            sc = {s for s in full_gt if scene_w[s] == w}
            ev.tracks_gt = {s: full_gt[s] for s in sc}
            ev.tracks_pred = {s: full_pr[s] for s in sc}  # 없으면 KeyError — 빠진 장면을 넘기지 않는다
            mw, _ = ev.evaluate()
            r = summarize(mw, cfg); r["n_scenes"] = len(sc)
            res["weather"][w] = r
            print(f"  {w}: 장면 {len(sc)} AMOTA {r['amota']}", flush=True)
        json.dump(res, open(outf, "w"), indent=1)
        print(f"[OK] {name} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
