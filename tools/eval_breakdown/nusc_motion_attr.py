# 수정(2026-12-01): 새 파일 — nuScenes 동적/정적을 '공식 주석 속성' 기준으로 나눈 추적 AMOTA 와 검출(보조) 계산.
#   사용자 12-01 결정: "추적 AMOTA 동적/정적 분리는 다른 논문들이 쓰는 기준을 참고". 규칙은 결과를 보기 전에
#   docs/thesis_results_tables_20261201.md §0.2 '공식 속성 기준' 에 적었다(이 파일의 attr_group 과 같음).
#   - 상자 상태: vehicle.moving·pedestrian.moving = dynamic; vehicle.stopped/parked, pedestrian.standing/sitting_lying_down,
#     cycle.without_rider = static; cycle.with_rider = GT 속력 ≥ 0.5 m/s dynamic(AV2 장면 흐름 Dynamic 정의) / < 0.5 static / NaN unknown;
#     barrier·traffic_cone = static(속성 없음, 정적 클래스); 그 밖에 속성 없음 = unknown.
#   - 분할 방식: Waymo Open Dataset VELOCITY breakdown(GT 전용 분할). devkit 정합은 전체 GT 로 그대로 하고,
#     그룹 g 지표에는 g 의 GT 에 대한 MATCH/SWITCH/MISS 만, 다른 그룹 GT 와 정합된 예측은 제외, 미정합 예측은
#     2 m 안 최근접 같은 클래스 GT 가 다른 그룹이면 제외(그 밖 FP). 회상 문턱은 g 의 GT 수로 다시 정한다.
#   - 재현 검사: 그룹 'all'(모든 GT 포함, 제외 없음)이 기존 AMOTA·mAP·NDS 와 ±1e-6 이 아니면 중단.
#   기존 결과 파일(results_nusc.json, results_nusc_tracking_relink.json)만 읽는다. GPU·재추론 없음.
#   사용:
#     CUDA_VISIBLE_DEVICES="" python tools/eval_breakdown/nusc_motion_attr.py lookup
#     CUDA_VISIBLE_DEVICES="" python tools/eval_breakdown/nusc_motion_attr.py track <모델> [...]
#     CUDA_VISIBLE_DEVICES="" python tools/eval_breakdown/nusc_motion_attr.py det <모델> [...]
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT_ROOT, SPEED_TH, NUSC_MODELS

LOOKUP_F = os.path.join(OUT_ROOT, "nusc", "val_attr_lookup.json")
EXCL_DIST = 2.0  # m, 미정합 예측을 다른 그룹 GT 와 '겹친다' 고 보는 거리(devkit 추적 정합 반경 = 검출 TP 거리 문턱)
DYN_ATTR = {"vehicle.moving", "pedestrian.moving"}
STA_ATTR = {"vehicle.stopped", "vehicle.parked", "pedestrian.standing", "pedestrian.sitting_lying_down", "cycle.without_rider"}
STATIC_CLASSES = {"barrier", "traffic_cone"}
GROUPS = ("dynamic", "static")


def attr_group(cls, attr, vel):
    if cls in STATIC_CLASSES:
        return "static"
    if attr in DYN_ATTR:
        return "dynamic"
    if attr in STA_ATTR:
        return "static"
    if attr == "cycle.with_rider":
        sp = float(np.hypot(vel[0], vel[1]))
        if np.isnan(sp):
            return "unknown"
        return "dynamic" if sp >= SPEED_TH else "static"
    return "unknown"


def speed_group(vel):
    sp = float(np.hypot(vel[0], vel[1]))
    return "unknown" if np.isnan(sp) else ("dynamic" if sp >= SPEED_TH else "static")


def restore_collections():
    # 수정(2026-12-01): nusc_track_weather.py 와 같은 이름 복원(motmetrics 1.1.3 의 collections.Iterable, Py3.10 에서 제거됨)
    import collections, collections.abc
    for _n in ("Iterable", "Mapping", "Sequence", "Callable"):
        if not hasattr(collections, _n):
            setattr(collections, _n, getattr(collections.abc, _n))


# ------------------------------------------------------------------ lookup
def cmd_lookup():
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    nusc = NuScenes(version="v1.0-trainval", dataroot="data/nuscenes", verbose=False)
    amap = {a["token"]: a["name"] for a in nusc.attribute}
    val = set(create_splits_scenes()["val"])
    out = {}
    for s in nusc.sample:
        if nusc.get("scene", s["scene_token"])["name"] not in val:
            continue
        for at in s["anns"]:
            a = nusc.get("sample_annotation", at)
            assert len(a["attribute_tokens"]) <= 1
            out[s["token"] + "|" + a["instance_token"]] = amap[a["attribute_tokens"][0]] if a["attribute_tokens"] else ""
    json.dump(out, open(LOOKUP_F, "w"))
    print("lookup", len(out), LOOKUP_F)


# ------------------------------------------------------------------ tracking
def make_tracking_class(lookup):
    from nuscenes.eval.tracking.algo import TrackingEvaluation
    from nuscenes.eval.tracking.data_classes import TrackingMetricData
    from nuscenes.eval.tracking.mot import MOTAccumulatorCustom
    import sklearn.metrics

    class GroupTrackingEvaluation(TrackingEvaluation):
        GROUP = "all"  # 'all' = devkit 그대로(재현 검사)

        def _grp(self, b):
            if self.GROUP == "all":
                return "all"
            return attr_group(b.tracking_name, lookup[b.sample_token + "|" + b.tracking_id], b.velocity)

        def _grp_count(self):
            n = 0
            for sc in self.tracks_gt.values():
                for fr in sc.values():
                    n += sum(1 for b in fr if b.tracking_name == self.class_name and self._grp(b) == self.GROUP)
            return n

        def accumulate(self):
            if self._grp_count() == 0:
                return TrackingMetricData()  # devkit 과 같은 nan 규칙(GT 없는 클래스 → 평균에서 빠짐)
            return super().accumulate()

        def compute_thresholds(self, gt_box_count):
            return super().compute_thresholds(self._grp_count())

        def accumulate_threshold(self, threshold=None):
            accs, scores = [], []
            for scene_id in self.tracks_gt.keys():
                acc = MOTAccumulatorCustom()
                frame_id = 0
                scene_tracks_gt = self.tracks_gt[scene_id]
                scene_tracks_pred = self.tracks_pred[scene_id]
                frame_info = {}
                for timestamp in scene_tracks_gt.keys():
                    frame_gt = [f for f in scene_tracks_gt[timestamp] if f.tracking_name == self.class_name]
                    frame_pred = [f for f in scene_tracks_pred[timestamp] if f.tracking_name == self.class_name]
                    if threshold is not None:
                        frame_pred = [f for f in frame_pred if f.tracking_score >= threshold]
                    gt_ids = [gg.tracking_id for gg in frame_gt]
                    pred_ids = [tt.tracking_id for tt in frame_pred]
                    if len(gt_ids) == 0 and len(pred_ids) == 0:
                        continue
                    if len(frame_gt) == 0 or len(frame_pred) == 0:
                        distances = np.ones((0, 0))
                    else:
                        gt_boxes = np.array([b.translation[:2] for b in frame_gt])
                        pred_boxes = np.array([b.translation[:2] for b in frame_pred])
                        distances = sklearn.metrics.pairwise.euclidean_distances(gt_boxes, pred_boxes)
                    # 그룹 정보(정합 전 거리로 계산 — 정합 자체는 devkit 그대로)
                    out_oids = {b.tracking_id for b in frame_gt if self._grp(b) != self.GROUP}
                    excl_hids = set()
                    if out_oids and distances.size:
                        near = np.argmin(distances, axis=0)
                        for j, p in enumerate(frame_pred):
                            if distances[near[j], j] < EXCL_DIST and frame_gt[near[j]].tracking_id in out_oids:
                                excl_hids.add(p.tracking_id)
                    distances = distances.copy()
                    distances[distances >= self.dist_th_tp] = np.nan
                    acc.update(gt_ids, pred_ids, distances, frameid=frame_id)
                    # 수정(2026-12-01): 점수는 devkit 과 똑같이 '정합된 id 를 가진 모든 예측' 의 점수를 모은다(같은 프레임에 같은
                    #   tracking_id 가 둘 이상인 결과가 있어(relink 결과 s0 187 상자) id→점수 dict 로는 devkit 회상 문턱과 달라졌음 — 재현 실패 원인)
                    frame_info[frame_id] = (out_oids, excl_hids, [(p.tracking_id, p.tracking_score) for p in frame_pred])
                    frame_id += 1
                # 그룹 g 에 속하지 않는 사건 제거(Waymo GT 전용 분할 규칙)
                idx, ev = [], []
                kept_match = {}
                for (fid, eid), e in zip(acc._indices, acc._events):
                    typ, oid, hid = e[0], e[1], e[2]
                    out_oids, excl_hids, sc = frame_info[fid]
                    has_oid = isinstance(oid, str)
                    if has_oid and oid in out_oids:
                        continue  # 다른 그룹 GT 의 MATCH/SWITCH/MISS/RAW → 제외
                    if typ == "FP" and hid in excl_hids:
                        continue  # 미정합 예측이 다른 그룹 GT 와 겹침 → FP 아님
                    if typ == "RAW" and not has_oid and hid in excl_hids:
                        continue
                    idx.append((fid, eid)); ev.append(e)
                    if threshold is None and typ == "MATCH":
                        kept_match.setdefault(fid, set()).add(hid)
                if threshold is None:
                    for fid in sorted(kept_match):
                        scores.extend(s_ for h, s_ in frame_info[fid][2] if h in kept_match[fid])
                accs.append(MOTAccumulatorCustom.new_event_dataframe_with_data(idx, ev) if idx else
                            MOTAccumulatorCustom.new_event_dataframe())
            acc_merged = MOTAccumulatorCustom.merge_event_dataframes(accs)
            return acc_merged, scores

    return GroupTrackingEvaluation


def track_summary(metrics, cfg):
    s = metrics.serialize()
    per = s["label_metrics"]["amota"]
    valid = [c for c in cfg.class_names if per.get(c) is not None and not np.isnan(per[c])]
    return {"amota": float(np.mean([per[c] for c in valid])) if valid else None, "amota_devkit": s.get("amota"),
            "amotp_devkit": s.get("amotp"),
            "per_class_amota": {c: (None if per.get(c) is None or np.isnan(per[c]) else float(per[c])) for c in cfg.class_names},
            "per_class_ids": {c: s["label_metrics"]["ids"].get(c) for c in cfg.class_names},
            "classes_without_gt": [c for c in cfg.class_names if c not in valid]}


def cmd_track(models):
    restore_collections()
    import nuscenes.eval.tracking.evaluate as tev
    from nuscenes.eval.common.config import config_factory
    lookup = json.load(open(LOOKUP_F))
    G = make_tracking_class(lookup)
    tev.TrackingEvaluation = G  # TrackingEval.evaluate 가 클래스별로 만드는 평가기를 그룹판으로(group 'all' = 원본과 같은 동작)
    for name in models:
        ed = NUSC_MODELS[name]
        rf = os.path.join(ed, "results_nusc_tracking_relink.json")
        out_dir = os.path.join(OUT_ROOT, "nusc", name); os.makedirs(out_dir, exist_ok=True)
        outf = os.path.join(out_dir, "motion_attr_track.json")
        if os.path.exists(outf):
            print("[있음]", outf); continue
        t0 = time.time()
        cfg = config_factory("tracking_nips_2019")
        ev = tev.TrackingEval(config=cfg, result_path=rf, eval_set="val", output_dir=os.path.join(out_dir, "_trk_tmp_attr"),
                              nusc_version="v1.0-trainval", nusc_dataroot="data/nuscenes", verbose=False)
        # GT 상자 그룹 개수(속성 규칙)·속성 없는 주석 수
        cnt = {}
        for sc in ev.tracks_gt.values():
            for fr in sc.values():
                for b in fr:
                    k = (b.tracking_name, attr_group(b.tracking_name, lookup[b.sample_token + "|" + b.tracking_id], b.velocity))
                    cnt[k] = cnt.get(k, 0) + 1
        G.GROUP = "all"
        m, _ = ev.evaluate()
        full = track_summary(m, cfg)
        ref = json.load(open(os.path.join(ed, "tracking", "metrics_summary.json")))
        res = {"model": name, "src": rf, "rule": "nuScenes attribute (Waymo GT-only breakdown), see §0.2",
               "gt_counts": {f"{c}|{g}": n for (c, g), n in sorted(cnt.items())},
               "full": full, "repro": {"amota": full["amota_devkit"], "ref": ref["amota"]}}
        if abs(full["amota_devkit"] - ref["amota"]) > 1e-6:
            json.dump(res, open(outf + ".repro_fail.json", "w"), indent=1)
            raise SystemExit(f"[재현 실패] {name} {full['amota_devkit']} vs {ref['amota']}")
        print(f"[재현] {name} AMOTA {full['amota_devkit']:.4f}=={ref['amota']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        res["groups"] = {}
        for g in GROUPS:
            G.GROUP = g
            mg, _ = ev.evaluate()
            res["groups"][g] = track_summary(mg, cfg)
            print(f"  {g}: AMOTA {res['groups'][g]['amota']}", flush=True)
        json.dump(res, open(outf, "w"), indent=1)
        print(f"[OK] {name} {time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ detection
def accumulate_g(gt_boxes, pred_boxes, class_name, dist_fcn, dist_th, gt_in, pred_excl):
    """devkit detection.algo.accumulate 와 같은 정합(점수순 탐욕, 최근접 미사용 GT). gt_in(id)→그룹 g 인가, pred_excl = 미정합 시 제외할 예측 id.
    gt_in 가 모두 True 이고 pred_excl 가 비면 devkit 과 같은 값."""
    from nuscenes.eval.detection.data_classes import DetectionMetricData
    from nuscenes.eval.common.utils import center_distance, scale_iou, yaw_diff, velocity_l2, attr_acc, cummean
    npos = len([1 for b in gt_boxes.all if b.detection_name == class_name and gt_in(b)])
    if npos == 0:
        return DetectionMetricData.no_predictions()
    plist = [b for b in pred_boxes.all if b.detection_name == class_name]
    confs = [b.detection_score for b in plist]
    sortind = [i for (v, i) in sorted((v, i) for (i, v) in enumerate(confs))][::-1]
    tp, fp, conf = [], [], []
    md = {k: [] for k in ("trans_err", "vel_err", "scale_err", "orient_err", "attr_err", "conf")}
    taken = set()
    for ind in sortind:
        p = plist[ind]
        min_dist, mi = np.inf, None
        for gi, g in enumerate(gt_boxes[p.sample_token]):
            if g.detection_name == class_name and (p.sample_token, gi) not in taken:
                d = dist_fcn(g, p)
                if d < min_dist:
                    min_dist, mi = d, gi
        if min_dist < dist_th:
            taken.add((p.sample_token, mi))
            gm = gt_boxes[p.sample_token][mi]
            if not gt_in(gm):
                continue  # 다른 그룹 GT 와 정합 → 이 그룹에서는 TP 도 FP 도 아님
            tp.append(1); fp.append(0); conf.append(p.detection_score)
            md["trans_err"].append(center_distance(gm, p))
            md["vel_err"].append(velocity_l2(gm, p))
            md["scale_err"].append(1 - scale_iou(gm, p))
            period = np.pi if class_name == "barrier" else 2 * np.pi
            md["orient_err"].append(yaw_diff(gm, p, period=period))
            md["attr_err"].append(1 - attr_acc(gm, p))
            md["conf"].append(p.detection_score)
        else:
            if id(p) in pred_excl:
                continue
            tp.append(0); fp.append(1); conf.append(p.detection_score)
    if len(md["trans_err"]) == 0:
        return DetectionMetricData.no_predictions()
    tp = np.cumsum(tp).astype(float); fp = np.cumsum(fp).astype(float); conf = np.array(conf)
    prec = tp / (fp + tp); rec = tp / float(npos)
    rec_interp = np.linspace(0, 1, DetectionMetricData.nelem)
    prec = np.interp(rec_interp, rec, prec, right=0)
    conf = np.interp(rec_interp, rec, conf, right=0)
    rec = rec_interp
    for k in md:
        if k == "conf":
            continue
        tmp = cummean(np.array(md[k]))
        md[k] = np.interp(conf[::-1], md["conf"][::-1], tmp[::-1])[::-1]
    return DetectionMetricData(recall=rec, precision=prec, confidence=conf, trans_err=md["trans_err"], vel_err=md["vel_err"],
                               scale_err=md["scale_err"], orient_err=md["orient_err"], attr_err=md["attr_err"])


def det_eval(gt, pr, cfg, gt_in, pred_excl):
    from nuscenes.eval.detection.algo import calc_ap, calc_tp
    TPM = ["trans_err", "scale_err", "orient_err", "vel_err", "attr_err"]
    per = {}
    for c in cfg.class_names:
        npos = sum(1 for b in gt.all if b.detection_name == c and gt_in(b))
        if npos == 0:
            per[c] = None; continue
        mds = {d: accumulate_g(gt, pr, c, cfg.dist_fcn_callable, d, gt_in, pred_excl) for d in cfg.dist_ths}
        ap = float(np.mean([calc_ap(mds[d], cfg.min_recall, cfg.min_precision) for d in cfg.dist_ths]))
        tp = {}
        for m in TPM:
            if (c == "traffic_cone" and m in ("attr_err", "vel_err", "orient_err")) or (c == "barrier" and m in ("attr_err", "vel_err")):
                tp[m] = float("nan")
            else:
                tp[m] = float(calc_tp(mds[cfg.dist_th_tp], cfg.min_recall, m))
        per[c] = dict(ap=ap, npos=npos, **tp)
    valid = [c for c in cfg.class_names if per[c] is not None]
    mAP = float(np.mean([per[c]["ap"] for c in valid]))
    errs = {}
    for m in TPM:
        v = [per[c][m] for c in valid]
        errs[m] = float(np.nanmean(v)) if not np.all(np.isnan(v)) else None
    nds = float((cfg.mean_ap_weight * mAP + sum(max(0.0, 1 - errs[m]) for m in TPM)) / (cfg.mean_ap_weight + len(TPM)))
    return dict(mAP=mAP, NDS=nds, tp_errors=errs, per_class=per, classes_without_gt=[c for c in cfg.class_names if per[c] is None],
                n_gt=int(sum(per[c]["npos"] for c in valid)))


def cmd_det(models):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.data_classes import DetectionBox
    from nuscenes.eval.common.loaders import load_prediction, load_gt, add_center_dist, filter_eval_boxes
    nusc = NuScenes(version="v1.0-trainval", dataroot="data/nuscenes", verbose=False)
    cfg = config_factory("detection_cvpr_2019")
    gt = load_gt(nusc, "val", DetectionBox, verbose=False)
    gt = add_center_dist(nusc, gt)
    gt = filter_eval_boxes(nusc, gt, cfg.class_range, verbose=False)
    gg = {id(b): attr_group(b.detection_name, b.attribute_name, b.velocity) for b in gt.all}
    cross = {}
    for b in gt.all:
        k = f"{b.detection_name}|attr={gg[id(b)]}|speed0.5={speed_group(b.velocity)}"
        cross[k] = cross.get(k, 0) + 1
    for name in models:
        ed = NUSC_MODELS[name]
        out_dir = os.path.join(OUT_ROOT, "nusc", name); os.makedirs(out_dir, exist_ok=True)
        outf = os.path.join(out_dir, "motion_attr_det.json")
        if os.path.exists(outf):
            print("[있음]", outf); continue
        t0 = time.time()
        pr, _ = load_prediction(os.path.join(ed, "results_nusc.json"), cfg.max_boxes_per_sample, DetectionBox, verbose=False)
        pr = add_center_dist(nusc, pr)
        pr = filter_eval_boxes(nusc, pr, cfg.class_range, verbose=False)
        # 예측 → 2 m 안 최근접 같은 클래스 GT 의 그룹(없으면 None)
        near_g = {}
        for t in pr.sample_tokens:
            gts = gt[t]
            gxy = np.array([q.translation[:2] for q in gts], np.float64).reshape(-1, 2)
            gcls = np.array([q.detection_name for q in gts])
            for b in pr[t]:
                if not len(gts):
                    near_g[id(b)] = None; continue
                d = np.hypot(gxy[:, 0] - b.translation[0], gxy[:, 1] - b.translation[1])
                d[gcls != b.detection_name] = np.inf
                k = int(np.argmin(d))
                near_g[id(b)] = gg[id(gts[k])] if d[k] < EXCL_DIST else None
        full = det_eval(gt, pr, cfg, lambda b: True, set())
        ref = json.load(open(os.path.join(ed, "metrics_summary.json")))
        res = {"model": name, "src": os.path.join(ed, "results_nusc.json"), "gt_cross_counts": cross, "full": full,
               "repro": {"mAP": full["mAP"], "ref_mAP": ref["mean_ap"], "NDS": full["NDS"], "ref_NDS": ref["nd_score"]}}
        if abs(full["mAP"] - ref["mean_ap"]) > 1e-6 or abs(full["NDS"] - ref["nd_score"]) > 1e-6:
            json.dump(res, open(outf + ".repro_fail.json", "w"), indent=1)
            raise SystemExit(f"[재현 실패] {name}: {res['repro']}")
        print(f"[재현] {name} mAP {full['mAP']:.4f} NDS {full['NDS']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        res["groups"] = {}
        for g in GROUPS:
            excl = {i for i, ng in near_g.items() if ng is not None and ng != g}
            r = det_eval(gt, pr, cfg, lambda b, g=g: gg[id(b)] == g, excl)
            res["groups"][g] = r
            print(f"  {g}: GT {r['n_gt']} mAP {r['mAP']:.4f} NDS {r['NDS']:.4f} mAVE {r['tp_errors']['vel_err']}", flush=True)
        res["unknown_gt"] = int(sum(1 for b in gt.all if gg[id(b)] == "unknown"))
        json.dump(res, open(outf, "w"), indent=1)
        print(f"[OK] {name} {time.time()-t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["lookup", "track", "det"])
    ap.add_argument("models", nargs="*")
    a = ap.parse_args()
    os.chdir(ROOT)
    {"lookup": lambda: cmd_lookup(), "track": lambda: cmd_track(a.models), "det": lambda: cmd_det(a.models)}[a.cmd]()


if __name__ == "__main__":
    main()
