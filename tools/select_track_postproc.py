# 수정(2026-11-24): 사용자 지시 "추적 후처리(점수 문턱·ID 재연결) 설정을 train 부분집합에서만 고른다(val 튜닝 금지)" — 새 파일.
"""추적 후처리 설정 선택(train 부분집합) · 적용(val 최종 결과).

입력  : tools/nusc_trainsub_eval.py infer 가 만든 <dir>(results.pkl·meta.json·trainsub_cfg.py). 추론은 다시 하지 않는다 —
        점수 문턱·ID 재연결은 results.pkl 위의 후처리라(모델·시간 뱅크와 무관) 후보마다 같은 출력에서 정확히 재현된다.
select: CPU. 격자
          추적 점수 문턱 thr ∈ {0.1, 0.15, 0.2, 0.25, 0.3}
          × 재연결 { 끔 } ∪ { 켬: 게이트 배율 s ∈ {0.75, 1.0, 1.25}(models/loader/nuscenes/track_relink.py GATE 클래스별 거리 × s)
                              × 트랙 유지 프레임 max_age ∈ {2, 3, 5} }   (기본 = 켬, s 1.0, max_age 3 = 현 평가 설정)
          = 50 후보. 후보마다 NuScenes3DDataset.format_tracking_results(thr) → relink_track_ids(gate×s, max_age) →
          NuScenes3DDataset._evaluate_single_tracking(devkit TrackingEval, 분할 'train' = 부분집합 장면) — 평가와 같은 함수.
        선택 규칙(결과를 보기 전에 고정): AMOTA 최대 후보(같으면 AMOTP 작은 것 → 기본 설정에 가까운 것: |thr−0.2| 작은 것, s=1·max_age=3,
          재연결 켬). 그 후보의 AMOTA 가 기본 설정 AMOTA 보다 0.001 이상 높지 않으면 기본 설정을 유지한다(잡음 수준의 차이로 바꾸지 않음).
        출력: <dir>/track_sel/{tracking_grid.json, selection.json, cfg_options.txt, checkpoint.txt}
          cfg_options.txt = tools/test.py --cfg-options 한 줄(evaluation.eval_mode.tracking_threshold=… tracking_relink=…).
          게이트 배율·max_age 는 config 로 넘길 수 없어(데이터셋이 track_relink 기본값으로 부름) selection.json 에만 있고,
          최종 값은 apply 로 계산한다(selection.json 의 cfg_options_exact = 기본 배율·max_age 이거나 재연결 끔이면 True).
apply : CPU. 평가 config(val) + 최종 평가의 results.pkl 에 고른 설정을 그대로 적용해 val 추적 지표를 낸다(→ <out>/tracking_trainsel.json).
        --ref_dir(같은 results.pkl 의 tools/test.py 평가 폴더)를 주면, 고른 설정이 그 평가에 쓰인 설정(문턱 0.2·재연결 기본/끔)과 같을 때
        AMOTA 가 그 평가 값과 같은지 확인한다(다르면 멈춤 — 재현 검사).
사용  : CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/select_track_postproc.py select --dir <trainsub dir> --checkpoint <ckpt> [--workers 8]
        CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/select_track_postproc.py apply <test_cfg> <val results.pkl> --selection <selection.json> --out <dir> [--ref_dir <eval dir>]
"""
import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import time

THRS = [0.1, 0.15, 0.2, 0.25, 0.3]
GATE_SCALES = [0.75, 1.0, 1.25]
MAX_AGES = [2, 3, 5]
DEFAULT = dict(thr=0.2, relink=True, gate_scale=1.0, max_age=3)
MARGIN = 0.001
KEEP = ("amota", "amotp", "recall", "motar", "mota", "ids", "frag", "tp", "fp", "fn")

_G = {}   # fork 로 자식에 넘기는 데이터셋·결과(복사 없이 공유)


def grid():
    g = []
    for t in THRS:
        g.append(dict(thr=t, relink=False, gate_scale=None, max_age=None))
        for s in GATE_SCALES:
            for a in MAX_AGES:
                g.append(dict(thr=t, relink=True, gate_scale=s, max_age=a))
    return g


def tag(c):
    return f"thr{c['thr']}_" + (f"relink_s{c['gate_scale']}_a{c['max_age']}" if c["relink"] else "norelink")


def is_default(c):
    return c["relink"] and c["thr"] == DEFAULT["thr"] and c["gate_scale"] == 1.0 and c["max_age"] == 3


def _cache_nuscenes():
    """자식 프로세스마다 NuScenes(trainval) 표를 한 번만 읽게 TrackingEval 이 부르는 이름을 캐시 생성자로 바꾼다(값 동일)."""
    import nuscenes.eval.tracking.evaluate as TE
    if getattr(TE, "_hipad_cached", False):
        return
    orig = TE.NuScenes
    cache = {}

    def cached(version, verbose=False, dataroot=None):
        k = (version, os.path.realpath(dataroot))
        if k not in cache:
            cache[k] = orig(version=version, verbose=verbose, dataroot=dataroot)
        return cache[k]
    TE.NuScenes = cached
    TE._hipad_cached = True


def eval_one(c, workdir):
    """후보 1 개: 데이터셋 평가와 같은 함수로 제출 → (재연결) → devkit 추적 평가. 제출 json 은 지표만 남기고 지운다."""
    import collections
    import collections.abc
    for _n in ("Iterable", "Mapping", "Sequence", "Callable"):   # dataset._evaluate_single_tracking 과 같은 이름 복원
        if not hasattr(collections, _n):
            setattr(collections, _n, getattr(collections.abc, _n))
    from projects.mmdet3d_plugin.models.loader.nuscenes.track_relink import GATE, relink_track_ids
    _cache_nuscenes()
    ds, res = _G["ds"], _G["res"]
    d = os.path.join(workdir, tag(c))
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, "track.json")
    ds.format_tracking_results(res, p, thresh=c["thr"])
    stat = None
    if c["relink"]:
        sub = json.load(open(p))
        stat = relink_track_ids(sub["results"], ds.data_infos, gate={k: v * c["gate_scale"] for k, v in GATE.items()},
                                max_age=c["max_age"])
        json.dump(sub, open(p, "w"))
    t0 = time.time()
    det = ds._evaluate_single_tracking(p, d)
    os.remove(p)
    out = dict(c, **{k: float(det[f"tracking/{k}"]) for k in KEEP if f"tracking/{k}" in det},
               relink_stat=stat, seconds=round(time.time() - t0, 1))
    print(f"[후보] {tag(c)}: AMOTA {out['amota']:.4f} AMOTP {out['amotp']:.4f} ({out['seconds']}s)", flush=True)
    return out


def _worker(args):
    return eval_one(*args)


def choose(table):
    dflt = [t for t in table if is_default(t)]
    assert len(dflt) == 1
    dflt = dflt[0]
    key = lambda t: (-t["amota"], t["amotp"], abs(t["thr"] - DEFAULT["thr"]),
                     0 if not t["relink"] else abs((t["gate_scale"] or 1.0) - 1.0) + abs((t["max_age"] or 3) - 3) / 10,
                     0 if t["relink"] else 1)
    best = sorted(table, key=key)[0]
    chosen = best if best["amota"] >= dflt["amota"] + MARGIN else dflt
    return chosen, dflt, best


def cfg_options(c):
    return f"evaluation.eval_mode.tracking_threshold={c['thr']} evaluation.eval_mode.tracking_relink={c['relink']}"


def cmd_select(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from tools.nusc_trainsub_eval import load_run, train_subset_split
    m, cfg, ds, res, names = load_run(a.dir)
    if os.path.realpath(a.checkpoint) != m["checkpoint"]:
        raise SystemExit(f"기록 체크포인트 {m['checkpoint']} != --checkpoint {os.path.realpath(a.checkpoint)}")
    if ds.eval_split != "train":
        raise SystemExit("train 부분집합 기록이 아니다 — val 로 고르지 않는다")
    out = os.path.join(a.dir, "track_sel")
    work = os.path.join(out, "grid")
    os.makedirs(work, exist_ok=True)
    G = grid()
    _G.update(ds=ds, res=res)
    t0 = time.time()
    with train_subset_split(names):       # fork 전에 덮어써 자식도 같은 분할을 본다
        if a.workers > 1:
            with mp.get_context("fork").Pool(a.workers) as pool:
                table = pool.map(_worker, [(c, work) for c in G], chunksize=1)
        else:
            table = [eval_one(c, work) for c in G]
    chosen, dflt, best = choose(table)
    exact = (not chosen["relink"]) or (chosen["gate_scale"] == 1.0 and chosen["max_age"] == 3)
    sel = dict(choice={k: chosen[k] for k in ("thr", "relink", "gate_scale", "max_age")}, cfg_options_exact=exact,
               chosen_amota=chosen["amota"], default_amota=dflt["amota"], best=dict((k, best[k]) for k in ("thr", "relink",
               "gate_scale", "max_age", "amota", "amotp")),
               rule=f"AMOTA 최대(같으면 AMOTP 작음 → 기본 설정에 가까움); 기본(thr 0.2·재연결 켬 s1·max_age 3) 대비 +{MARGIN} 미만이면 기본 유지",
               split="train", scene_stride=m["scene_stride"], n=len(res), n_scenes=len(names), checkpoint=m["checkpoint"],
               grid=dict(thr=THRS, gate_scale=GATE_SCALES, max_age=MAX_AGES), seconds=round(time.time() - t0, 1))
    json.dump(table, open(os.path.join(out, "tracking_grid.json"), "w"), indent=1)
    json.dump(sel, open(os.path.join(out, "selection.json"), "w"), indent=1, ensure_ascii=False)
    open(os.path.join(out, "cfg_options.txt"), "w").write(cfg_options(chosen) + "\n")
    open(os.path.join(out, "checkpoint.txt"), "w").write(m["checkpoint"] + "\n")
    shutil.rmtree(work, ignore_errors=True) if not a.keep_grid_dirs else None
    print("선택:", json.dumps(sel["choice"]), "| --cfg-options", cfg_options(chosen), f"| exact={exact}")


def cmd_apply(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from mmdet.datasets import build_dataset
    from tools.nusc_trainsub_eval import load_results, setup_cfg
    sel = json.load(open(a.selection))
    c = dict(sel["choice"])
    cfg, _ = setup_cfg(a.config)
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", None)
    ds = build_dataset(cfg.data.test)
    if ds.eval_split not in (None, "val") or not cfg.data.test.ann_file.endswith("_val.pkl"):
        raise SystemExit("apply 는 val 최종 결과 전용")
    res = load_results(a.results)
    if len(res) != len(ds.data_infos):
        raise RuntimeError(f"결과 {len(res)} != val 표본 {len(ds.data_infos)}")
    _G.update(ds=ds, res=res)
    os.makedirs(a.out, exist_ok=True)
    r = eval_one(c, os.path.join(a.out, "track_apply"))
    check = None
    if a.ref_dir and c["thr"] == 0.2 and (is_default(c) or not c["relink"]):
        sub = "tracking" if c["relink"] else "tracking_raw"
        ref = json.load(open(os.path.join(a.ref_dir, sub, "metrics_summary.json")))["amota"]
        check = dict(ref=os.path.join(a.ref_dir, sub), ref_amota=ref, diff=abs(ref - r["amota"]))
        if check["diff"] > 1e-9:
            raise RuntimeError(f"재현 검사 실패: apply AMOTA {r['amota']} != 평가 {ref}")
    out = dict(selection=a.selection, choice=c, results=os.path.realpath(a.results), metrics=r, reproduce_check=check,
               split="val", tool="tools/select_track_postproc.py apply")
    json.dump(out, open(os.path.join(a.out, "tracking_trainsel.json"), "w"), indent=1, ensure_ascii=False)
    print("[apply]", json.dumps(dict(choice=c, amota=r["amota"], amotp=r["amotp"], check=check), ensure_ascii=False))


def parse():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--dir", required=True); s.add_argument("--checkpoint", required=True)
    s.add_argument("--workers", type=int, default=int(os.environ.get("TRACK_WORKERS", "8")))
    s.add_argument("--keep_grid_dirs", action="store_true")
    p = sub.add_parser("apply")
    p.add_argument("config"); p.add_argument("results"); p.add_argument("--selection", required=True)
    p.add_argument("--out", required=True); p.add_argument("--ref_dir", default=None)
    return ap.parse_args()


if __name__ == "__main__":
    sys.path.insert(0, ".")
    a = parse()
    cmd_select(a) if a.cmd == "select" else cmd_apply(a)
