# 수정(2026-12-01): 새 파일 — nuScenes 지도 mAP 를 날씨(Day/Rain/Night) 별로 계산.
#   프로젝트 VectorEvaluate(SparseDrive 평가기 이식, chamfer 0.5/1.0/1.5) 의 GT 수집·표본별 매칭(_evaluate_single_worker)·
#   AP(average_precision 'area') 를 그대로 쓴다. 매칭이 표본 단위라 부분집합 = 전체 매칭 결과를 그 표본만 모아 집계한 것.
#   전체 집합 mAP 가 평가 로그의 mAP_normal 과 같은지 먼저 확인(재현 검사, 다르면 중단). tools/eval_nusc_breakdown.py 의 절차와 같다.
#   사용:
#     python tools/eval_breakdown/nusc_map_weather.py tokens            # 표본 → 날씨·장면 표 (한 번)
#     python tools/eval_breakdown/nusc_map_weather.py gtcache           # 지도 GT 캐시 (한 번)
#     python tools/eval_breakdown/nusc_map_weather.py run <모델> [...]  # 모델별
import argparse, glob, json, os, pickle, re, sys, time
from functools import partial
from multiprocessing import get_context
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT_ROOT, nusc_weather, NUSC_WEATHERS, NUSC_MODELS, NUSC_TEST_CONFIG

TOK_F = os.path.join(OUT_ROOT, "nusc", "val_sample_weather.json")
GT_F = os.path.join(OUT_ROOT, "nusc", "map_gt_cache.pkl")


def cmd_tokens(a):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes
    nusc = NuScenes(version="v1.0-trainval", dataroot="data/nuscenes", verbose=False)
    val = set(create_splits_scenes()["val"])
    out = {}
    for sc in nusc.scene:
        if sc["name"] not in val:
            continue
        w = nusc_weather(sc["description"])
        t = sc["first_sample_token"]
        while t:
            out[t] = {"weather": w, "scene": sc["token"], "scene_name": sc["name"], "desc": sc["description"]}
            t = nusc.get("sample", t)["next"]
    os.makedirs(os.path.dirname(TOK_F), exist_ok=True)
    json.dump(out, open(TOK_F, "w"))
    from collections import Counter
    print(len(out), Counter(v["weather"] for v in out.values()),
          Counter(v["weather"] for v in {v["scene"]: v for v in out.values()}.values()))


def cmd_gtcache(a):
    import importlib; importlib.import_module("mmdet3d_plugin")
    from mmcv import Config
    from mmdet3d_plugin.models.loader.evaluation.map.vector_eval import VectorEvaluate
    cfg = Config.fromfile(NUSC_TEST_CONFIG)
    mev = VectorEvaluate(cfg.eval_config, n_workers=2)
    gts = mev.gts
    pickle.dump({"gts": gts, "id2cat": mev.id2cat, "thresholds": mev.thresholds}, open(GT_F, "wb"))
    print("GT", len(gts))


def map_ap(tpfp_by_cls, num_gts, thresholds, average_precision):
    res = {}
    for label, lst in tpfp_by_cls.items():
        if num_gts[label] == 0:
            res[label] = None; continue
        aps = {}
        for thr in thresholds:
            arr = np.vstack([x[thr] for x in lst]) if lst else np.zeros((0, 3))
            o = np.argsort(-arr[:, -1]); tp = np.cumsum(arr[o, 0]); fp = np.cumsum(arr[o, 1])
            eps = np.finfo(np.float32).eps
            aps[thr] = float(average_precision(tp / max(num_gts[label], eps), tp / np.maximum(tp + fp, eps), "area"))
        res[label] = {"AP": float(np.mean(list(aps.values()))), "AP_thr": aps, "n_gt": int(num_gts[label])}
    valid = [v["AP"] for v in res.values() if v is not None]
    return dict(per_class=res, mAP=float(np.mean(valid)) if valid else None)


def ref_map_from_log(ed):
    logs = sorted(glob.glob(os.path.join(ed, "eval*.log")))
    for lf in logs[::-1]:
        m = re.findall(r"mAP_normal = ([0-9.]+)", open(lf, errors="ignore").read())
        if m:
            return float(m[-1]), lf
    return None, None


def cmd_run(a):
    import importlib; importlib.import_module("mmdet3d_plugin")
    from mmdet3d_plugin.models.loader.evaluation.map.vector_eval import _evaluate_single_worker, _init_worker_threads
    from mmdet3d_plugin.models.loader.evaluation.map.AP import average_precision
    G = pickle.load(open(GT_F, "rb")); gts, id2cat, thr = G["gts"], G["id2cat"], G["thresholds"]
    W = json.load(open(TOK_F))
    labels = list(id2cat.keys())
    pool = get_context("spawn").Pool(a.workers, initializer=_init_worker_threads)
    fn = partial(_evaluate_single_worker, thresholds=thr, metric="chamfer")
    for name in a.models:
        ed = NUSC_MODELS[name]
        out_dir = os.path.join(OUT_ROOT, "nusc", name); os.makedirs(out_dir, exist_ok=True)
        outf = os.path.join(out_dir, "map_weather.json")
        if os.path.exists(outf):
            print("[있음]", outf); continue
        t0 = time.time()
        preds = json.load(open(os.path.join(ed, "submission_vector.json")))["results"]
        tokens = list(gts.keys())
        assert set(tokens) <= set(W), "날씨 표에 없는 표본"
        jobs, keys = [], []
        for t in tokens:
            p = preds[t]  # 없으면 KeyError — 빠진 표본을 조용히 넘기지 않는다
            for l in labels:
                pv = [(v, s) for v, s, lb in zip(p["vectors"], p["scores"], p["labels"]) if lb == l]
                jobs.append(([x[0] for x in pv], [x[1] for x in pv], gts[t][l])); keys.append((t, l))
        outs = pool.starmap(fn, jobs, chunksize=64)
        by = {}
        for (t, l), o in zip(keys, outs):
            by.setdefault(t, {})[l] = o

        def agg(tk):
            tpfp = {l: [by[t][l] for t in tk] for l in labels}
            ngt = {l: sum(len(gts[t][l]) for t in tk) for l in labels}
            r = map_ap(tpfp, ngt, thr, average_precision)
            r["per_class"] = {id2cat[k]: v for k, v in r["per_class"].items()}
            return r
        full = agg(tokens)
        ref, lf = ref_map_from_log(ed)
        res = {"model": name, "src": os.path.join(ed, "submission_vector.json"), "full": full,
               "repro": {"mAP": full["mAP"], "ref_mAP_normal": ref, "ref_log": lf}}
        if ref is None or abs(full["mAP"] - ref) > 5e-5:
            json.dump(res, open(outf + ".repro_fail.json", "w"), indent=1)
            raise SystemExit(f"[재현 실패] {name}: {full['mAP']} vs {ref}")
        res["weather"] = {}
        for w in NUSC_WEATHERS:
            tk = [t for t in tokens if W[t]["weather"] == w]
            r = agg(tk); r["n_samples"] = len(tk)
            res["weather"][w] = r
        json.dump(res, open(outf, "w"), indent=1)
        print(f"[OK] {name} 지도 {full['mAP']:.4f} (로그 {ref:.4f}) " +
              " ".join(f"{w} {res['weather'][w]['mAP']:.4f}" for w in NUSC_WEATHERS) + f" {time.time()-t0:.0f}s", flush=True)
    pool.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("tokens"); sp.add_parser("gtcache")
    r = sp.add_parser("run"); r.add_argument("models", nargs="+"); r.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    os.chdir(ROOT); sys.path.insert(0, ROOT)
    {"tokens": cmd_tokens, "gtcache": cmd_gtcache, "run": cmd_run}[a.cmd](a)
