# 수정(2026-12-01): 새 파일 — nuScenes 검출을 날씨(Day/Rain/Night)·동적/정적(GT 속력 0.5 m/s)으로 나눠 AP·TP 오차·NDS 계산.
#   devkit DetectionEval(detection_cvpr_2019) 의 적재·필터·accumulate·calc_ap·calc_tp 를 그대로 쓴다(전체 집합 값이
#   기존 metrics_summary.json 과 같은지 먼저 확인 = 재현 검사, 다르면 중단).
#   분할 규칙(사전 고정, common.py):
#     - 날씨: 표본 단위(장면 description). GT·예측 모두 그 표본만.
#     - 동적/정적: GT 상자 global 속도 크기 ≥ 0.5 → dynamic, < 0.5 → static, NaN(devkit 이 속도를 못 구한 상자) → unknown(따로 보고, 버리지 않음).
#       예측 상자: 같은 표본·같은 클래스 GT 중 중심(xy) 최근접이 2.0 m 이내면 그 GT 의 그룹, 아니면 예측 자신의 속도 크기로 dynamic/static.
#     - 부분집합에 GT 가 없는 클래스는 AP·TP 평균에서 뺀다(devkit 은 0/1 로 채움). 뺀 클래스를 json 에 기록.
#     - NDS = devkit 식 (5·mAP + Σ max(0, 1 − TP오차)) / 10, TP 오차는 GT 있는 클래스의 nanmean(devkit 과 같은 nan 규칙).
#   사용: CUDA_VISIBLE_DEVICES="" python tools/eval_breakdown/nusc_det_breakdown.py <모델이름> [<모델이름> ...]
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT_ROOT, SPEED_TH, PRED_ASSIGN_DIST, nusc_weather, NUSC_WEATHERS, NUSC_MODELS

TP_METRICS = ["trans_err", "scale_err", "orient_err", "vel_err", "attr_err"]


def subset(eb, keep_fn):
    from nuscenes.eval.common.data_classes import EvalBoxes
    out = EvalBoxes()
    for t in eb.sample_tokens:
        out.add_boxes(t, [b for b in eb[t] if keep_fn(t, b)])
    return out


def evaluate(gt, pr, cfg):
    from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp
    per = {}
    for c in cfg.class_names:
        npos = sum(1 for b in gt.all if b.detection_name == c)
        if npos == 0:
            per[c] = None
            continue
        mds = {d: accumulate(gt, pr, c, cfg.dist_fcn_callable, d) for d in cfg.dist_ths}
        ap = float(np.mean([calc_ap(mds[d], cfg.min_recall, cfg.min_precision) for d in cfg.dist_ths]))
        tp = {}
        for m in TP_METRICS:
            if c == "traffic_cone" and m in ("attr_err", "vel_err", "orient_err"):
                tp[m] = float("nan")
            elif c == "barrier" and m in ("attr_err", "vel_err"):
                tp[m] = float("nan")
            else:
                tp[m] = float(calc_tp(mds[cfg.dist_th_tp], cfg.min_recall, m))
        per[c] = dict(ap=ap, npos=npos, **tp)
    valid = [c for c in cfg.class_names if per[c] is not None]
    mAP = float(np.mean([per[c]["ap"] for c in valid])) if valid else None
    errs = {}
    for m in TP_METRICS:
        v = [per[c][m] for c in valid]
        errs[m] = float(np.nanmean(v)) if valid and not np.all(np.isnan(v)) else None
    nds = None
    if mAP is not None and all(errs[m] is not None for m in TP_METRICS):
        nds = float((cfg.mean_ap_weight * mAP + sum(max(0.0, 1 - errs[m]) for m in TP_METRICS)) /
                    (cfg.mean_ap_weight + len(TP_METRICS)))
    return dict(mAP=mAP, NDS=nds, tp_errors=errs, per_class=per,
                classes_without_gt=[c for c in cfg.class_names if per[c] is None],
                n_gt=int(sum(per[c]["npos"] for c in valid)), n_pred=int(len(pr.all)))


def motion_groups(gt, pr):
    """GT·예측 상자 → 'dynamic'/'static'/'unknown'. 키 = id(box)."""
    g = {}
    for b in gt.all:
        sp = float(np.hypot(*b.velocity[:2]))
        g[id(b)] = "unknown" if np.isnan(sp) else ("dynamic" if sp >= SPEED_TH else "static")
    pg = {}
    n_by = {"matched_gt": 0, "own_speed": 0}
    for t in pr.sample_tokens:
        gts = gt[t]
        gxy = np.array([q.translation[:2] for q in gts], np.float64).reshape(-1, 2)
        gcls = np.array([q.detection_name for q in gts])
        for b in pr[t]:
            best = None
            if len(gts):
                d = np.hypot(gxy[:, 0] - b.translation[0], gxy[:, 1] - b.translation[1])
                d[gcls != b.detection_name] = np.inf
                k = int(np.argmin(d))
                if d[k] <= PRED_ASSIGN_DIST:
                    best = gts[k]
            if best is not None:
                pg[id(b)] = g[id(best)]; n_by["matched_gt"] += 1
            else:
                sp = float(np.hypot(*b.velocity[:2]))
                pg[id(b)] = "unknown" if np.isnan(sp) else ("dynamic" if sp >= SPEED_TH else "static")
                n_by["own_speed"] += 1
    return g, pg, n_by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    os.chdir(ROOT)
    from nuscenes.nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.data_classes import DetectionBox
    from nuscenes.eval.common.loaders import load_prediction, load_gt, add_center_dist, filter_eval_boxes
    t0 = time.time()
    nusc = NuScenes(version="v1.0-trainval", dataroot="data/nuscenes", verbose=False)
    cfg = config_factory("detection_cvpr_2019")
    gt = load_gt(nusc, "val", DetectionBox, verbose=False)
    gt = add_center_dist(nusc, gt)
    gt = filter_eval_boxes(nusc, gt, cfg.class_range, verbose=False)
    wsplit = {t: nusc_weather(nusc.get("scene", nusc.get("sample", t)["scene_token"])["description"]) for t in gt.sample_tokens}
    print(f"GT 적재 {time.time()-t0:.0f}s", flush=True)
    for name in a.models:
        ed = NUSC_MODELS[name]
        out_dir = os.path.join(OUT_ROOT, "nusc", name); os.makedirs(out_dir, exist_ok=True)
        outf = os.path.join(out_dir, "det.json")
        if os.path.exists(outf):
            print(f"[있음] {outf}"); continue
        t1 = time.time()
        pr, _ = load_prediction(os.path.join(ed, "results_nusc.json"), cfg.max_boxes_per_sample, DetectionBox, verbose=False)
        assert set(pr.sample_tokens) == set(gt.sample_tokens)
        pr = add_center_dist(nusc, pr)
        pr = filter_eval_boxes(nusc, pr, cfg.class_range, verbose=False)
        res = {"model": name, "src": os.path.join(ed, "results_nusc.json"),
               "rules": {"weather": "scene description: night→Night, else rain→Rain, else Day",
                         "motion": f"GT |v|>= {SPEED_TH} dynamic, < static, NaN unknown; pred: nearest same-class GT ≤{PRED_ASSIGN_DIST} m else own |v|"}}
        full = evaluate(gt, pr, cfg)
        ref = json.load(open(os.path.join(ed, "metrics_summary.json")))
        res["full"] = full
        res["repro"] = {"mAP": full["mAP"], "ref_mAP": ref["mean_ap"], "NDS": full["NDS"], "ref_NDS": ref["nd_score"]}
        if abs(full["mAP"] - ref["mean_ap"]) > 1e-6 or abs(full["NDS"] - ref["nd_score"]) > 1e-6:
            raise SystemExit(f"[재현 실패] {name}: {res['repro']}")
        print(f"[재현] {name} mAP {full['mAP']:.4f}=={ref['mean_ap']:.4f} NDS {full['NDS']:.4f}=={ref['nd_score']:.4f} ({time.time()-t1:.0f}s)", flush=True)
        res["weather"] = {}
        for w in NUSC_WEATHERS:
            keep = lambda t, b, w=w: wsplit[t] == w
            r = evaluate(subset(gt, keep), subset(pr, keep), cfg)
            r["n_samples"] = sum(1 for t in gt.sample_tokens if wsplit[t] == w)
            r["n_scenes"] = len({nusc.get("sample", t)["scene_token"] for t in gt.sample_tokens if wsplit[t] == w})
            res["weather"][w] = r
            print(f"  {w}: 표본 {r['n_samples']} mAP {r['mAP']:.4f} NDS {r['NDS']:.4f}", flush=True)
        g, pg, n_by = motion_groups(gt, pr)
        res["motion"] = {"pred_assignment_counts": n_by}
        for grp in ("dynamic", "static", "unknown"):
            r = evaluate(subset(gt, lambda t, b: g[id(b)] == grp), subset(pr, lambda t, b: pg[id(b)] == grp), cfg)
            res["motion"][grp] = r
            print(f"  {grp}: GT {r['n_gt']} pred {r['n_pred']} mAP {r['mAP']} NDS {r['NDS']}", flush=True)
        json.dump(res, open(outf, "w"), indent=1)
        print(f"[OK] {name} {time.time()-t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
