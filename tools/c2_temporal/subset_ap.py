# 신규(2026-12-03, C2-LS 사전 등록 지표): 보류 175 장면(train 분할) 결과 pkl 의 부분집합 검출 AP — 장거리(> 30 m)·정지 물체.
#   nuScenes 검출 AP 정의(중심 거리 문턱 0.5/1/2/4 m, 101 점 재현율, 최소 재현율·정밀도 0.1 을 빼고 정규화, 클래스 평균)를 따른다.
#   GT 거르기 = 공식 filter_eval_boxes 와 같게 클래스 거리(class_range)·라이다+레이더 점 0 개 제거(자전거 거치대 필터는 없음 — 전체 mAP 검증으로 차이 확인).
#   부분집합: range = GT·예측 둘 다 중심 거리 (30 m, class_range] (그 범위에 GT 가 없는 클래스는 평균에서 뺌),
#             static = GT 속도 < 0.5 m/s 인 GT 만 평가 대상, 이동 GT 와 짝이 되는 예측은 무시(TP·FP 아님) — 무시 영역 방식.
"""사용: python tools/c2_temporal/subset_ap.py <eval_dir(results.pkl 있는 곳)> [--pkl held] → <eval_dir>/subset_ap.json"""
import argparse, json, os, pickle, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tools"))
HELD = os.path.join(ROOT, "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl")
CLS = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
RANGE = dict(car=50, truck=50, bus=50, trailer=50, construction_vehicle=50, pedestrian=40, motorcycle=40, bicycle=40, traffic_cone=30, barrier=30)
TH = (0.5, 1.0, 2.0, 4.0)
MAX_BOXES = 500
R_FAR, V_STATIC = 30.0, 0.5


def ap_one(pred_xy, pred_sc, pred_sample, gt_xy, gt_sample, ignore_xy, ignore_sample, th):
    """클래스 하나·문턱 하나. 무시 GT 와 짝인 예측은 뺀다. 반환 AP(nuScenes calc_ap)."""
    n_gt = len(gt_xy)
    if n_gt == 0:
        return np.nan
    order = np.argsort(-pred_sc, kind="stable")
    gt_by = {}
    for j, s in enumerate(gt_sample):
        gt_by.setdefault(s, []).append(j)
    ig_by = {}
    for j, s in enumerate(ignore_sample):
        ig_by.setdefault(s, []).append(j)
    taken = np.zeros(n_gt, bool); igt = np.zeros(len(ignore_xy), bool)
    tp, fp = [], []
    for i in order:
        s = pred_sample[i]; best, bj = np.inf, -1
        for j in gt_by.get(s, []):
            if taken[j]:
                continue
            d = np.linalg.norm(gt_xy[j] - pred_xy[i])
            if d < best:
                best, bj = d, j
        if bj >= 0 and best < th:
            taken[bj] = True; tp.append(1); fp.append(0); continue
        ign = False
        for j in ig_by.get(s, []):
            if not igt[j] and np.linalg.norm(ignore_xy[j] - pred_xy[i]) < th:
                igt[j] = True; ign = True; break
        if ign:
            continue
        tp.append(0); fp.append(1)
    if not tp:
        return 0.0
    tp, fp = np.cumsum(tp).astype(float), np.cumsum(fp).astype(float)
    prec = tp / np.maximum(tp + fp, 1e-9); rec = tp / n_gt
    rl = np.linspace(0, 1, 101)
    pi = np.interp(rl, rec, prec, right=0)
    p = pi[round(100 * 0.1) + 1:] - 0.1
    p[p < 0] = 0
    return float(np.mean(p)) / (1 - 0.1)


def evaluate(res, infos):
    out = {}
    P = {c: dict(xy=[], sc=[], s=[], v=[]) for c in range(10)}
    G = {c: dict(xy=[], s=[], v=[]) for c in range(10)}
    for i, (r, x) in enumerate(zip(res, infos)):
        b = r["img_bbox"]; bx = b["boxes_3d"].numpy(); sc = b["scores_3d"].numpy(); lb = b["labels_3d"].numpy()
        top = np.argsort(-sc)[:MAX_BOXES]
        for k in top:
            c = int(lb[k]); d = np.linalg.norm(bx[k, :2])
            if d > RANGE[CLS[c]]:
                continue
            P[c]["xy"].append(bx[k, :2]); P[c]["sc"].append(sc[k]); P[c]["s"].append(i); P[c]["v"].append(np.linalg.norm(bx[k, 7:9]))
        gb = np.asarray(x["gt_boxes"]).reshape(-1, 7); gn = np.asarray(x["gt_names"]).astype(str)
        npts = np.asarray(x["num_lidar_pts"]) + np.asarray(x["num_radar_pts"]); gv = np.asarray(x["gt_velocity"]).reshape(-1, 2)
        for j in range(len(gb)):
            if gn[j] not in CLS or npts[j] <= 0:
                continue
            c = CLS.index(gn[j]); d = np.linalg.norm(gb[j, :2])
            if d > RANGE[gn[j]]:
                continue
            G[c]["xy"].append(gb[j, :2]); G[c]["s"].append(i); G[c]["v"].append(np.linalg.norm(np.nan_to_num(gv[j])))
    A = lambda d, k: np.asarray(d[k], float).reshape(-1, 2) if k == "xy" else np.asarray(d[k])   # noqa: E731
    for name in ("all", "far", "static"):
        per = {}
        for c in range(10):
            pxy, psc, ps = A(P[c], "xy"), A(P[c], "sc"), A(P[c], "s")
            gxy, gs, gv = A(G[c], "xy"), A(G[c], "s"), A(G[c], "v")
            ixy, isamp = np.zeros((0, 2)), np.zeros(0, int)
            if name == "far":
                pm = np.linalg.norm(pxy, axis=1) > R_FAR; gm = np.linalg.norm(gxy, axis=1) > R_FAR
                pxy, psc, ps, gxy, gs = pxy[pm], psc[pm], ps[pm], gxy[gm], gs[gm]
            elif name == "static":
                st = gv < V_STATIC
                ixy, isamp = gxy[~st], gs[~st]; gxy, gs = gxy[st], gs[st]
            aps = [ap_one(pxy, psc, ps, gxy, gs, ixy, isamp, th) for th in TH]
            per[CLS[c]] = dict(ap=float(np.mean(aps)) if np.isfinite(aps).all() else None, n_gt=int(len(gxy)))
        vals = [v["ap"] for v in per.values() if v["ap"] is not None]
        out[name] = dict(mAP=float(np.mean(vals)), n_cls=len(vals), per_class=per)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("eval_dir"); ap.add_argument("--pkl", default=HELD)
    a = ap.parse_args()
    import nusc_trainsub_eval as E
    _, _, ds, res, _ = E.load_run(a.eval_dir)               # 평가기와 같은 데이터셋 순서(정렬 포함)
    infos = ds.data_infos
    assert len(res) == len(infos), (len(res), len(infos))
    o = evaluate(res, infos)
    json.dump(o, open(os.path.join(a.eval_dir, "subset_ap.json"), "w"), indent=1)
    print({k: round(v["mAP"], 4) for k, v in o.items()})


if __name__ == "__main__":
    main()
