# 수정(2026-11-30): 사용자 결정 "val 추가 기록 승인"(11-30) — 새 파일. 사전 등록 docs/splat_lang_gain_20261130.md §0.3-1·§0.5·§0.6.
"""val 에서 상자 rescore 와 (train 에서 고른) splat rescore 의 계획 지표 차(이득)를 같은 추론 한 번으로 잰다. 값은 하나도 고르지 않는다.

단계
  dump  : (GPU 1장) val 전체를 평가와 같은 경로(cfg.data.test, 배치 1, 순서대로, rescore_mode=box, 결정적 커널)로 추론하며
          SparsePlanDecoder.select 입력(정답 명령 묶음 16 모드 logit·궤적, 검출 앵커·확신도, 모션)을 기록한다.
          기록 방식은 tools/select_splat_rescore.py dump 와 같다(분할만 val, 장면 부분집합 없음). rescore 는 계획 후처리라
          시간 뱅크·다음 프레임에 영향이 없다 → 한 번의 기록으로 상자·splat 두 규칙을 정확히 재현.
  eval  : (CPU) 기록에 상자 rescore / train 선택 설정(selection.json choice)을 적용해 평가기(tools/eval_nusc_planning.py)와 같은
          누적 평균 L2·obj_box_col 을 낸다. 검사(하나라도 어긋나면 멈춤 — 건너뛰지 않음):
            (1) 오프라인 상자 선택 = 기록 때 모델 출력(plan_temp_2hz), 표본마다
            (2) 오프라인 선택 splat = 체인 val 평가 results.pkl 의 plan_temp_2hz, 표본마다(같은 체크포인트·같은 설정)
            (3) 오프라인 선택 splat 지표 = 체인 planning_nusc.json L2 avg·obj_box_col avg
  auroc : (CPU) train 부분집합 기록(체인의 splat_rescore_trainsel/dump.pt)에서 (표본, 모드) GT 충돌을 max_t P_S 로 가르는 AUROC,
          갈래 간 차(시드 평균) 의 장면 붓스트랩 1,000 회 CI. P_S 는 시드마다 train 선택 σ_v(선택이 box 이면 σ_v=0 — §1 11-30 부록).
  judge : 사전 등록 §0.5 판정(Welch 95 % CI, 9 짝 부호, 지지/반대/불명확).
"""
import argparse
import functools
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, ".")
SCORE_THRESH = 0.15
T = 6


def _cum(v):
    c = [float(v[:j + 1].mean()) for j in range(T)]
    return (c[1] + c[3] + c[5]) / 3


def _pd_from_cfg(cfg):
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    pdcfg = dict(cfg.model.head.onedecoder_head.plan_decoder)
    pdcfg.update(rescore_mode="box", splat_sigma_v=None, splat_penalty=None)
    return build_from_cfg(pdcfg, BBOX_CODERS)


def _choose(pd, S, mode, sv=None, lam=None):
    import torch
    sel = []
    for s in S:
        r = s["cmd_rec"]
        if r["conf"].numel() == 0:
            sel.append(int(r["cls"].argmax())); continue
        x = (r["cls"][None].clone(), r["reg"][None], r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None])
        if mode == "box":
            c, _ = pd.rescore(*x, ego_fut_mode=x[1].shape[1])
        else:
            c, _ = pd.rescore_splat(*x, sigma_v=sv, penalty=lam)
        sel.append(int(c[0].argmax()))
    return torch.tensor(sel)


def cmd_dump(a):
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd not in ("1", "2"):
        raise SystemExit("이 기록은 GPU1·GPU2 전용(사용자 지시 11-30) — CUDA_VISIBLE_DEVICES=1 또는 2")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(체인 val 평가와 같은 결정적 커널)")
    import torch
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector
    from tools.select_splat_rescore import _setup
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, "dump.pt")
    if os.path.exists(outp):   # 아래 torch.load(weights_only=False)·pickle 은 이 저장소가 만든 기록만 읽는다(외부 파일 아님)
        old = torch.load(outp, map_location="cpu", weights_only=False)
        if os.path.realpath(old["checkpoint"]) != os.path.realpath(a.checkpoint):
            raise SystemExit(f"{outp} 는 다른 체크포인트({old['checkpoint']})의 기록")
        print(f"[완료] {outp} 이미 있음(같은 체크포인트)"); return
    cfg = _setup(a.config, {"model.head.onedecoder_head.plan_decoder.rescore_mode": "box"})
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    torch.backends.cudnn.benchmark = False
    import copy
    dcfg = copy.deepcopy(cfg.data.test); dcfg.test_mode = True; dcfg.pop("samples_per_gpu", None)
    ds = build_dataset(dcfg)
    if not os.path.basename(ds.ann_file).endswith("_val.pkl"):
        raise SystemExit(f"ann_file {ds.ann_file} 이 val 이 아니다")
    infos = ds.data_infos
    set_random_seed(0, deterministic=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load
    torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, a.checkpoint, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    pd = model.module.head.onedecoder_head.plan_decoder
    assert pd.rescore_mode == "box", pd.rescore_mode
    gi = [tuple(t) for t in pd.anchor_types].index(("temp", "2hz"))
    rec = {}
    orig_select = pd.select

    def rec_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        cmd = int(data["gt_ego_fut_cmd"].argmax(dim=-1)[0]) if cls_preds[gi].shape[1] > 1 else 0
        conf = det_output["classification"][-1].sigmoid().max(dim=-1).values[0].float()
        keep = conf >= SCORE_THRESH
        rec.clear()
        rec.update(cls=cls_preds[gi][0, cmd].detach().float().cpu(), reg=reg_preds[gi][0, cmd].detach().float().cpu(),
                   conf=conf[keep].cpu(), anchors=det_output["prediction"][-1][0][keep].detach().float().cpu(),
                   mcls=motion_output["classification"][-1].sigmoid()[0][keep].detach().float().cpu(),
                   mreg=motion_output["prediction"][-1].cumsum(-2)[0][keep][..., :pd.ego_fut_ts, :].detach().float().cpu())
        return orig_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = rec_select
    loader = build_dataloader(ds, samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    samples = []
    t0 = time.time()
    for i, data in enumerate(loader):
        if a.max_samples and i >= a.max_samples:
            break
        info = infos[i]
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        r = r.get("img_bbox", r)
        if not rec:
            raise RuntimeError(f"색인 {i}: select 가 불리지 않았다 — 기록 불가")
        m = np.asarray(info["gt_ego_fut_masks"], np.float32)
        samples.append(dict(idx=i, token=info["token"], cmd_rec=dict(rec), plan=np.asarray(r["plan_temp_2hz"], np.float32),
                            gt=np.asarray(info["gt_ego_fut_trajs"], np.float32).cumsum(0)[:6, :2], gt_mask=m,
                            fut=ds._get_fut_boxes(i, info) if (m == 1).all() else None))
        rec.clear()
        if (i + 1) % 500 == 0:
            el = time.time() - t0
            print(f"[{i + 1}/{len(infos)}] {el:.0f}s ({el / (i + 1):.3f}s/표본)", flush=True)
    torch.save(dict(samples=samples, config=a.config, checkpoint=os.path.realpath(a.checkpoint), split="val", n=len(samples), smoke=bool(a.max_samples),
                    ann_file=ds.ann_file), outp + ".tmp")
    os.replace(outp + ".tmp", outp)
    print(f"[완료] {outp}: 표본 {len(samples)} ({time.time() - t0:.0f}s)")


def cmd_eval(a):
    import torch
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "8")))
    from tools.eval_nusc_planning import single_coll
    from tools.select_splat_rescore import _setup
    cfg = _setup(a.config)
    pd = _pd_from_cfg(cfg)
    dump = torch.load(os.path.join(a.out, "dump.pt"), map_location="cpu", weights_only=False)
    if os.path.realpath(dump["checkpoint"]) != os.path.realpath(a.checkpoint):
        raise SystemExit(f"dump 체크포인트 {dump['checkpoint']} != {a.checkpoint}")
    sel = json.load(open(a.selection))
    if os.path.realpath(sel["checkpoint"]) != os.path.realpath(a.checkpoint) or sel["split"] != "train":
        raise SystemExit("selection.json 이 같은 체크포인트의 train 선택이 아니다")
    ch = sel["choice"]
    allS = dump["samples"]
    S = [s for s in allS if s["fut"] is not None]
    with torch.no_grad():
        box = _choose(pd, S, "box")
        mism1 = sum(int(np.abs(S[k]["cmd_rec"]["reg"][box[k]].numpy() - S[k]["plan"]).max() > 1e-4) for k in range(len(S)))
        if mism1:
            raise RuntimeError(f"검사 1 실패: 오프라인 상자 선택 ≠ 기록 출력 {mism1} 표본")
        spl = box.clone() if ch["rescore_mode"] == "box" else _choose(pd, S, "splat", ch["splat_sigma_v"], ch["splat_penalty"])

    def met(selv):
        L2 = torch.zeros(T); COL = torch.zeros(T)
        for k, s in enumerate(S):
            tr = s["cmd_rec"]["reg"][selv[k], :T].clone(); gt = torch.as_tensor(s["gt"])
            L2 += torch.sqrt(((tr - gt) ** 2).sum(-1))
            COL += (single_coll(tr, s["fut"]) & ~single_coll(gt, s["fut"])).float()
        return _cum(L2 / len(S)), _cum(COL / len(S))
    mb, ms = met(box), met(spl)
    # 검사 2·3: 체인 val 평가(같은 체크포인트, 선택 설정)와 같아야 한다
    tl = torch.load
    torch.load = functools.partial(tl, map_location="cpu", weights_only=False)
    try:
        res = pickle.load(open(a.chain_results, "rb"))
    finally:
        torch.load = tl
    smoke = dump.get("smoke", False)
    if not smoke and len(res) != len(allS):
        raise RuntimeError(f"체인 results.pkl 표본 수 {len(res)} != 기록 {len(allS)}")
    mism2 = 0
    for k, s in enumerate(S):
        p = np.asarray(res[s["idx"]].get("img_bbox", res[s["idx"]])["plan_temp_2hz"], np.float32)[:T]
        mism2 += int(np.abs(s["cmd_rec"]["reg"][spl[k], :T].numpy() - p).max() > 1e-4)
    pj = json.load(open(a.chain_planning))
    d3 = (abs(ms[0] - pj["L2"]["avg"]), abs(ms[1] - pj["obj_box_col"]["avg"]))
    ok = mism2 == 0 and (smoke or (d3[0] < 1e-5 and d3[1] < 1e-7 and pj["n_eval"] == len(S)))
    out = dict(checkpoint=dump["checkpoint"], config=a.config, choice=ch, n_eval=len(S), smoke=smoke,
               box=dict(L2=mb[0], col=mb[1]), splat_sel=dict(L2=ms[0], col=ms[1]),
               gain=dict(L2=mb[0] - ms[0], col_pct=100 * (mb[1] - ms[1])),
               check=dict(box_vs_record_mismatch=mism1, splat_vs_chain_mismatch=mism2, metric_absdiff_vs_chain=d3,
                          chain_n_eval=pj["n_eval"], PASS=bool(ok)))
    json.dump(out, open(os.path.join(a.out, "val_record.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, ensure_ascii=False))
    if not ok:
        raise SystemExit(f"검사 2·3 실패(splat 불일치 {mism2}, 지표 차 {d3}) — 판정에 쓰지 않음, 원인 조사 필요")


def cmd_auroc(a):
    import torch
    torch.set_num_threads(int(os.environ.get("SELECT_THREADS", "8")))
    from tools.eval_nusc_planning import single_coll
    from tools.select_splat_rescore import _setup
    from tools.teacher_world_model.gate_future_rescore import auroc
    infos = pickle.load(open("data/infos/nuscenes_infos_train.pkl", "rb"))["infos"]
    arms = {}
    for spec in a.arm:
        name, cfgp, *dirs = spec.split(",")
        pd = _pd_from_cfg(_setup(cfgp))
        per = []
        for d in dirs:
            dump = torch.load(os.path.join(d, "dump.pt"), map_location="cpu", weights_only=False)
            ch = json.load(open(os.path.join(d, "selection.json")))["choice"]
            sv = ch.get("splat_sigma_v", 0.0) if ch["rescore_mode"] == "splat" else 0.0
            S = [s for s in dump["samples"] if s["fut"] is not None]
            PS, Y, tok = [], [], []
            with torch.no_grad():
                for s in S:
                    r = s["cmd_rec"]; reg = r["reg"][None, :, :T].float(); gt = torch.as_tensor(s["gt"])
                    gc = single_coll(gt, s["fut"])
                    Y.append(torch.stack([(single_coll(reg[0, k].clone(), s["fut"]) & ~gc).any() for k in range(reg.shape[1])]))
                    if r["conf"].numel():
                        pd.rescore_splat(r["cls"][None].clone(), reg, r["mcls"][None], r["mreg"][None], r["anchors"][None],
                                         r["conf"][None], sigma_v=sv, penalty=1.0)   # P_S 는 λ 와 무관
                        PS.append(pd._splat_last_P[0].clone())
                    else:
                        PS.append(torch.zeros(reg.shape[1]))
                    tok.append(s["token"])
            per.append(dict(dir=d, sigma_v=sv, choice=ch, ps=torch.stack(PS).numpy(), y=torch.stack(Y).numpy(), tok=tok))
            print(f"[{name}] {d}: 표본 {len(S)} AUROC {auroc(per[-1]['ps'].ravel(), per[-1]['y'].ravel()):.4f}", flush=True)
        arms[name] = per
    names = list(arms)
    tok0 = arms[names[0]][0]["tok"]
    for n in names:
        for p in arms[n]:
            if p["tok"] != tok0:
                raise RuntimeError("갈래·시드 간 train 부분집합 표본이 다르다")
    tok2scene = {i["token"]: i["scene_token"] for i in infos}
    scenes = np.array([tok2scene[t] for t in tok0])
    us, inv = np.unique(scenes, return_inverse=True)
    members = [np.where(inv == u)[0] for u in range(len(us))]
    rng = np.random.default_rng(0)

    def mean_auc(n, ix):
        return float(np.mean([auroc(p["ps"][ix].ravel(), p["y"][ix].ravel()) for p in arms[n]]))
    full = np.arange(len(tok0))
    pt = {n: mean_auc(n, full) for n in names}
    diffs = []
    for _ in range(1000):
        b = rng.integers(0, len(us), len(us)); ix = np.concatenate([members[u] for u in b])
        diffs.append(mean_auc(names[0], ix) - mean_auc(names[1], ix))
    diffs = np.asarray(diffs)
    if np.isnan(diffs).mean() > 0.01:
        raise RuntimeError("붓스트랩 AUROC 정의 안 됨 비율 > 1 %")
    out = dict(arms={n: dict(mean_auroc=pt[n], per_seed=[dict(dir=p["dir"], sigma_v=p["sigma_v"], choice=p["choice"],
                                                              auroc=auroc(p["ps"].ravel(), p["y"].ravel())) for p in arms[n]])
                     for n in names},
               diff=f"{names[0]} - {names[1]}", d_auroc=pt[names[0]] - pt[names[1]],
               ci95=[float(np.nanpercentile(diffs, 2.5)), float(np.nanpercentile(diffs, 97.5))], n_boot=1000,
               n_samples=len(tok0), n_scenes=len(us))
    out["discrimination_diff"] = bool(out["ci95"][0] > 0 or out["ci95"][1] < 0)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "arms"}, ensure_ascii=False))


def cmd_judge(a):
    from scipy import stats as st

    def load(paths, kind):
        g = []
        for p in paths:
            d = json.load(open(p))
            if kind == "val":
                if not d["check"]["PASS"] or d.get("smoke"):
                    raise SystemExit(f"{p}: 검사 실패 기록은 판정에 쓰지 않는다")
                g.append((d["gain"]["col_pct"], d["gain"]["L2"]))
            else:   # train 부분집합: selection.json 상자 행 − 선택 행(box 선택이면 0)
                tb = d["table"]; b = tb[0]; ch = d["choice"]
                if ch["rescore_mode"] == "box":
                    g.append((0.0, 0.0)); continue
                s = [t for t in tb if t["mode"] == "splat" and t["sigma_v"] == ch["splat_sigma_v"] and t["penalty"] == ch["splat_penalty"]][0]
                g.append((100 * (b["col"] - s["col"]), b["L2"] - s["L2"]))
        return np.asarray(g)
    res = {}
    for kind, L, B in (("val", a.lang_val, a.base_val), ("train_subset", a.lang_train, a.base_train)):
        if not L or not B:
            continue
        gl, gb = load(L, kind), load(B, kind)
        r = {}
        for j, m in enumerate(("col_pct", "L2")):
            x, y = gl[:, j], gb[:, j]
            d = float(x.mean() - y.mean())
            vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
            se = float(np.sqrt(vx + vy))
            df = (vx + vy) ** 2 / ((vx ** 2 / (len(x) - 1) if vx > 0 else 0) + (vy ** 2 / (len(y) - 1) if vy > 0 else 0)) if se > 0 else float("inf")
            tq = st.t.ppf(0.975, df) if np.isfinite(df) else 1.959964
            k = int(sum(xi > yi for xi in x for yi in y))
            r[m] = dict(lang=x.tolist(), base_dn=y.tolist(), delta=d, se=se, welch_df=df, ci95=[d - tq * se, d + tq * se], k_pairs=k, n_pairs=len(x) * len(y))
        c, l2 = r["col_pct"], r["L2"]
        if c["delta"] > 0 and c["k_pairs"] >= 7 and l2["delta"] > -l2["se"]:
            v = "지지(H1)"
        elif c["delta"] < 0 and c["k_pairs"] <= 2:
            v = "반대"
        else:
            v = "불명확"
        r["verdict"] = v
        res[kind] = r
    res["primary"] = "val" if "val" in res else "train_subset"
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump"); d.add_argument("config"); d.add_argument("checkpoint"); d.add_argument("--out", required=True)
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--max_samples", type=int, default=0, help=">0: 처음 N 표본만 — 도구 시험 전용(smoke 표시, 판정에 못 씀)")
    e = sub.add_parser("eval"); e.add_argument("config"); e.add_argument("checkpoint"); e.add_argument("--out", required=True)
    e.add_argument("--selection", required=True); e.add_argument("--chain_results", required=True); e.add_argument("--chain_planning", required=True)
    u = sub.add_parser("auroc"); u.add_argument("--arm", action="append", required=True, help="이름,test_cfg,dir1,dir2,dir3 (두 번: lang 먼저)")
    u.add_argument("--out", required=True)
    j = sub.add_parser("judge"); j.add_argument("--out", required=True)
    for k in ("lang_val", "base_val", "lang_train", "base_train"):
        j.add_argument(f"--{k}", nargs="+", default=None)
    a = ap.parse_args()
    {"dump": cmd_dump, "eval": cmd_eval, "auroc": cmd_auroc, "judge": cmd_judge}[a.cmd](a)
