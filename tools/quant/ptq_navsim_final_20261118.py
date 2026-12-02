# 수정(2026-11-18): NAVSIM 최종 모델(safe-reward GRPO final_ema + 시드별 안전 판정 필터) 학습 후 양자화(PTQ) 정확도 표용 — 새 파일.
#   기존 tools/quant/ptq_navsim.py(11-09, 무수정)의 보정 창·누출 검사·가짜 양자화·ego DAF 출력 사영 규칙을 그대로 import 해 쓰고,
#   다음 넷만 다르다(이유: 최종 모델 평가 규약과 안전 판정 필터 입력을 한 번의 순전파로 맞추기 위해):
#   (1) 평가 규약 = 최종 모델 체인과 같음: HIPAD_DAF_DETERMINISTIC=1(결정적 deformable aggregation 순전파) + cudnn_benchmark=False 를 강제한다.
#       --nondet 행(잡음 바닥 측정용)만 예외: 결정적 스위치를 끄고 config 의 cudnn_benchmark=True 그대로(학습 때와 같은 비결정 경로).
#   (2) 한 번의 추론에서 navsim_pred.pkl(필터 없음) **과** 안전 판정 필터 입력 modes.npz(tools/navsim/safety_scorer/dump_eval_split.py 와 같은 키·모양)를
#       함께 만든다 → 필터 특징이 **양자화된 모델의 순전파**에서 나온다. 특징 = plan_refine.*.plan_cls_branch 의 마지막 호출 입력.
#       양자화 hook(입력 가짜 양자화)보다 **먼저** 도는 pre-hook(prepend=True)으로 잡는다 — bb_dec 범위에서 plan_cls_branch 자체가 양자화될 때
#       필터 헤드(fp32, 따로 붙는 모듈)가 읽는 값은 양자화 전 활성이기 때문. bb 범위에서는 두 값이 같다.
#       검증: 선택 궤적(rescore argmax 모드 → plan_lidar_to_ego_poses)이 이 실행의 navsim_pred.pkl 과 전 token 비트 일치(자기 일관성) —
#       apply_split.py(무수정)가 요구하는 verify.json(all_bit_identical, ref_pred)을 이 기준으로 쓴다.
#       --chain-ref 를 주면 체인(원 정밀도) navsim_pred.pkl 과의 비트 일치 token 수·궤적 차를 기록한다(원 정밀도 결정적 행은 전부 일치해야 함 → --require-chain-identical).
#   (3) 보정 amax 를 calib_amax.json 으로 남기고, navhard 행은 --calib-from <같은 시드 navtest 행 폴더> 로 **같은 양자화 모델**(같은 amax·같은 ego 규칙)을 다시 만든다
#       (navhard config 는 data.test 가 navhard 이므로 거기서 보정하지 않는다. 보정은 언제나 navtest test config 의 navtrain 창).
#   (4) GPU 규칙: GPU0(HIPAD_ALLOW_GPU0=1) 또는 GPU1(PTQ_ALLOW_GPU=1)만, 시작 때 여유 VRAM ≥ --min-free-gb(기본 40) 확인. 데이터 워커 ≤ 6.
#   가짜 양자화 = 정확도 시뮬레이션(연산은 원 정밀도) — 지연 이득을 뜻하지 않는다.
#   사용:
#     HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 python tools/quant/ptq_navsim_final_20261118.py <config> <ckpt> --out-dir <새 폴더> \
#       --quant int8 --scope bb [--limit-scenes 50] [--calib-from <navtest 행 폴더>] [--ego-amax-json a.json b.json | --exclude-ego-out] [--chain-ref <pred.pkl>]
import argparse
import hashlib
import json
import os
import os.path as osp
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(osp.abspath(__file__)).parents[2]
sys.path.insert(0, str(ROOT / "tools" / "quant"))
sys.path.insert(0, str(ROOT / "tools" / "navsim" / "safety_scorer"))
import ptq_fakequant as F  # noqa: E402  (저장소 경로 등록·torch.load shim)
import ptq_navsim as PN  # noqa: E402
from dump_eval_split import cmd_group, SENT  # noqa: E402  (명령 묶음 사상 — 덤프 도구와 같은 함수)

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmdet.apis import set_random_seed  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.datasets import build_dataloader as build_dataloader_origin  # noqa: E402

NAVTEST_INFOS = "data/infos/navsim_20261019/navsim_navtest.pkl"


def sha256_head(p, n=1 << 24):
    """체크포인트 동일성 확인용(앞 16 MiB + 크기)."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(n))
    h.update(str(osp.getsize(p)).encode())
    return h.hexdigest()


def gpu_gate(min_free_gb):
    dev = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    ok = (dev == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1") or (dev == "1" and os.environ.get("PTQ_ALLOW_GPU") == "1")
    if not ok:
        raise SystemExit(f"GPU '{dev}' 불허 — GPU0(HIPAD_ALLOW_GPU0=1) 또는 GPU1(PTQ_ALLOW_GPU=1)만. GPU2·GPU3 금지")
    free = int(subprocess.check_output(["nvidia-smi", "-i", dev, "--query-gpu=memory.free", "--format=csv,noheader,nounits"]).decode().split()[0])
    if free < min_free_gb * 1024:
        raise SystemExit(f"GPU{dev} 여유 VRAM {free} MiB < {min_free_gb} GiB")
    return dev, free


def calibrate(cfg_cal, args, stats):
    """ptq_navsim.build_quant_model 의 보정 부분과 같다(모델 A + 관측 hook, navtrain 창). 반환 amax·calls·excluded."""
    cal = PN.write_window_ann(cfg_cal, args.calib_windows, args.calib_seed, osp.join(args.out_dir, "calib_navtrain_windows.pkl"), "ptq_calib")
    stats["calib"] = cal
    mA = F.build_model(cfg_cal, args.checkpoint).cuda()
    PN.check_reset_on_scene(mA)
    hA, excluded = F.attach(mA, args.scope, args.quant)
    t0 = time.time()
    n = PN.run_windows(mA, PN.navtrain_dataset_cfg(cfg_cal, cal["ann_file"]), args.workers)
    stats["calib_sec"], stats["calib_frames"] = time.time() - t0, n
    print(f"[ptq-final] 보정 {n} 프레임 {stats['calib_sec']:.0f}s", flush=True)
    amax = {k: h.amax for k, (m, h) in hA.items()}
    calls = {k: h.calls for k, (m, h) in hA.items()}
    del mA, hA
    torch.cuda.empty_cache()
    return amax, calls, excluded


def build_quant_model(cfg, args, stats, amax, calls, excluded_cal):
    """ptq_navsim.build_quant_model 의 평가 모델(B) 부분과 같은 규칙: 접기 → 같은 대상 → ego DAF 출력 사영 규칙 → 가중치·활성 가짜 양자화."""
    model = F.build_model(cfg, args.checkpoint)
    hooks, excluded = F.attach(model, args.scope, args.quant)
    assert set(hooks) == set(amax) and excluded == excluded_cal, "보정·평가 모델의 대상 모듈이 다르다"
    amax = dict(amax)
    ego_names = [k for k in hooks if k.startswith("head.onedecoder_head.ego_deformable.") and k.endswith(".output_proj")]
    if args.exclude_ego_out:
        for k in ego_names:
            m, h = hooks.pop(k); m._forward_pre_hooks.clear(); excluded.append(k + "(ego DAF 출력, 규칙상 제외)")
    elif args.ego_amax_json:
        ov = {}
        for pj in args.ego_amax_json:
            pr = json.load(open(pj))
            if pr.get("dataset") != "navsim" or pr.get("split") != "navtrain":
                raise ValueError(f"{pj}: NAVSIM navtrain 탐침 결과가 아니다")
            if osp.abspath(pr.get("checkpoint", args.checkpoint)) != osp.abspath(args.checkpoint):
                raise ValueError(f"{pj}: 다른 체크포인트의 탐침")
            for k, v in pr["summary"].items():
                ov[k] = max(ov.get(k, 0.0), v["amax"])
            for k, v in pr.get("probe_quant_nonzero_pass", {}).items():
                ov[k] = max(ov.get(k, 0.0), v["amax"])
        stats["ego_amax_override"] = {k: dict(calib=amax[k], probe=ov.get(k, 0.0), used=max(amax[k], ov.get(k, 0.0))) for k in ego_names}
        for k in ego_names:
            amax[k] = max(amax[k], ov.get(k, 0.0))
    never = sorted(k for k in hooks if calls[k] == 0)
    wrel = {}
    for k, (m, h) in list(hooks.items()):
        if calls[k] == 0:
            continue
        h.amax = amax[k]; h.mode = "quant"
        wrel[k] = F.quantize_weight_(m, args.quant)
    for k in never:
        m, h = hooks.pop(k); m._forward_pre_hooks.clear()
    stats.update(n_quantized=len(hooks), never_called=never, excluded=excluded, act_amax_used={k: amax[k] for k in hooks},
                 weight_rel_err=wrel, amax_zero_modules=sorted(k for k, (m, h) in hooks.items() if h.amax == 0),
                 n_by_part={p: sum(1 for k in hooks if k.startswith(p)) for p in ("img_backbone", "img_neck", "head")})
    print(f"[ptq-final] 양자화 모듈 {len(hooks)} {stats['n_by_part']} / 미호출 {len(never)} / 제외 {len(excluded)}", flush=True)
    return model, hooks


def setup_cfg(path, args):
    cfg = Config.fromfile(path)
    if not args.nondet:
        cfg.merge_from_dict({"cudnn_benchmark": False})     # 체인 EVAL_EXTRA(cudnn_benchmark=False)와 같음
    elif not cfg.get("cudnn_benchmark", False):
        raise SystemExit("--nondet 인데 config cudnn_benchmark 가 True 가 아니다(비결정 경로가 아님)")
    F.import_plugin(cfg)
    if cfg.data.test.type not in ("NavsimTeacherDataset", "NavsimDataset"):
        raise ValueError(f"NAVSIM config 가 아니다({cfg.data.test.type})")
    if args.precision == "fp32":
        cfg.fp16 = None
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", None)
    cfg.data.workers_per_gpu = args.workers
    if cfg.get("work_dir", None) is None:
        cfg.work_dir = osp.join("./work_dirs", osp.splitext(osp.basename(path))[0])
    cfg.data.test.work_dir = cfg.work_dir
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="평가 test config(navtest TCFG 또는 navhard_test_cfg.py)")
    ap.add_argument("checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--precision", choices=["fp32", "mixed"], default="mixed")
    ap.add_argument("--quant", choices=["none", "int8", "fp8"], default="none")
    ap.add_argument("--scope", choices=["bb", "bb_dec"], default="bb")
    ap.add_argument("--nondet", action="store_true", help="잡음 바닥 행: 결정적 DAF 끔 + cudnn_benchmark=True(config 그대로)")
    ap.add_argument("--limit-scenes", type=int, default=0)
    ap.add_argument("--calib-cfg", default=None, help="보정용 config(navtest TCFG). 기본 = config. navhard 행은 --calib-from 을 쓴다")
    ap.add_argument("--calib-from", default=None, help="같은 체크포인트·quant·scope 의 navtest 행 폴더(calib_amax.json) — 보정 생략·같은 amax")
    ap.add_argument("--calib-windows", type=int, default=64)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--ego-amax-json", nargs="*", default=None)
    ap.add_argument("--exclude-ego-out", action="store_true")
    ap.add_argument("--chain-ref", default=None, help="체인(원 정밀도) navsim_pred.pkl — 비트 일치 token 수·궤적 차 기록")
    ap.add_argument("--require-chain-identical", action="store_true", help="--chain-ref 와 전 token 비트 일치가 아니면 실패(원 정밀도 결정적 행 확인)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-gpu-gb", type=float, default=30.0)
    ap.add_argument("--min-free-gb", type=float, default=40.0)
    a = ap.parse_args()

    dev, free = gpu_gate(a.min_free_gb)
    det = os.environ.get("HIPAD_DAF_DETERMINISTIC") == "1"
    if a.nondet == det:
        raise SystemExit("결정적 행은 HIPAD_DAF_DETERMINISTIC=1, --nondet 행은 그 변수를 지운 채로 실행")
    if a.workers > 6:
        raise SystemExit("워커 ≤ 6")
    if a.quant == "none" and (a.calib_from or a.ego_amax_json or a.exclude_ego_out):
        raise SystemExit("quant none 에 보정·ego 옵션")
    if a.calib_from and (a.ego_amax_json or a.exclude_ego_out):
        raise SystemExit("--calib-from 은 ego 규칙도 그 폴더의 것을 그대로 쓴다(따로 주지 않는다)")
    os.chdir(ROOT)
    out = Path(a.out_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} 가 비어 있지 않다(덮어쓰지 않음)")
    out.mkdir(parents=True, exist_ok=True)
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_gb * 2 ** 30 / tot), 0)

    cfg = setup_cfg(a.config, a)
    torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", False))
    set_random_seed(0, deterministic=False)   # tools/test.py·dump_eval_split.py 와 같음
    ck_hash = sha256_head(a.checkpoint)
    stats = dict(config=a.config, checkpoint=osp.abspath(a.checkpoint), ckpt_sha256_head=ck_hash, precision=a.precision, quant=a.quant,
                 scope=a.scope, nondet=a.nondet, daf_deterministic=det, cudnn_benchmark=torch.backends.cudnn.benchmark,
                 limit_scenes=a.limit_scenes, gpu=dev, gpu_free_mib_at_start=free, workers=a.workers, torch=torch.__version__,
                 tool="tools/quant/ptq_navsim_final_20261118.py", started=time.strftime("%F %T"))

    hooks = {}
    if a.quant != "none":
        if a.calib_from:
            cj = json.load(open(osp.join(a.calib_from, "calib_amax.json")))
            for k, v in (("ckpt_sha256_head", ck_hash), ("quant", a.quant), ("scope", a.scope), ("precision", a.precision)):
                if cj[k] != v:
                    raise SystemExit(f"--calib-from {k} 불일치: {cj[k]} ≠ {v}")
            amax, calls, excl = cj["amax"], cj["calls"], cj["excluded"]
            a.ego_amax_json, a.exclude_ego_out = cj["ego_amax_json"], cj["exclude_ego_out"]
            stats["calib_from"] = osp.abspath(a.calib_from)
        else:
            cfg_cal = setup_cfg(a.calib_cfg or a.config, a)
            if osp.realpath(cfg_cal.data.test.ann_file) != osp.realpath(NAVTEST_INFOS):
                raise SystemExit("보정 config 는 navtest test config 여야 한다(navhard 행은 --calib-from)")
            amax, calls, excl = calibrate(cfg_cal, a, stats)
            json.dump(dict(ckpt_sha256_head=ck_hash, checkpoint=osp.abspath(a.checkpoint), quant=a.quant, scope=a.scope, precision=a.precision,
                           amax=amax, calls=calls, excluded=excl, ego_amax_json=a.ego_amax_json, exclude_ego_out=a.exclude_ego_out,
                           calib=stats["calib"]), open(out / "calib_amax.json", "w"), indent=1, ensure_ascii=False, default=str)
        model, hooks = build_quant_model(cfg, a, stats, amax, calls, excl)
    else:
        model = F.build_model(cfg, a.checkpoint)
    PN.check_reset_on_scene(model)

    ann_full = cfg.data.test.ann_file
    if a.limit_scenes > 0:
        cfg.data.test.ann_file = PN.write_test_subset(ann_full, a.limit_scenes, str(out / f"first{a.limit_scenes}.pkl"))
    stats["ann_file"], stats["ann_full"] = cfg.data.test.ann_file, ann_full
    ds = build_dataset(cfg.data.test)
    dl = build_dataloader_origin(ds, samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)

    # ---- 필터 입력 포착(dump_eval_split.py 와 같은 값; 특징만 양자화 hook 앞에서)
    pdec = model.head.onedecoder_head.plan_decoder
    if pdec.rescore_mode != "box" or not pdec.with_rescore or list(pdec.anchor_types) != [("temp", "2hz")]:
        raise RuntimeError("가정 위반(rescore box·temp 2hz)")
    cap = {}
    orig = pdec.rescore

    def wrapped(plan_cls, *args, **kw):
        cap["raw"] = plan_cls.detach().float().cpu().numpy().copy()
        r = orig(plan_cls, *args, **kw)
        cap["resc"] = r[0].detach().float().cpu().numpy().copy()
        return r
    pdec.rescore = wrapped
    names = []
    for n, mod in model.named_modules():
        if n.startswith("head.onedecoder_head.plan_refine.") and n.endswith(".plan_cls_branch"):
            names.append(n)

            def pre(m, inp, _n=n):
                cap["feat"] = inp[0].detach().float().cpu().numpy().copy()
                cap["layer"] = _n

            def post(m, inp, outp):
                cap["cls"] = outp.detach().float().cpu().numpy().copy()
            mod.register_forward_pre_hook(pre, prepend=True)   # 양자화 pre-hook 보다 먼저 → 양자화 전 입력
            mod.register_forward_hook(post)
    stats["feature_hooked"] = names
    stats["feature_quantized_modules"] = [k for k in hooks if ".plan_cls_branch" in k]   # 수정(2026-11-18): 스모크 — plan_cls_branch 는 Sequential, 양자화 대상은 그 안 Linear

    from projects.mmdet3d_plugin.models.loader.navsim.dataset import plan_lidar_to_ego_poses  # noqa: E402
    dp = MMDataParallel(model.cuda(), device_ids=[0])
    rec = {k: [] for k in ("tokens", "frame_tokens", "cmd4", "cmd", "modes16", "poses16", "raw16", "resc16", "sel", "feat16", "veto16", "last_layer")}
    mine_sel = {}
    outputs = []
    for k, (m, h) in hooks.items():
        h.calls = 0
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        for i, data in enumerate(dl):
            cap.clear()
            res = dp(return_loss=False, rescale=True, **data)
            outputs.extend(res)
            info = ds.data_infos[i]
            if data["img_metas"].data[0][0]["token"] != info["token"]:
                raise RuntimeError(f"순서 불일치 {i}")
            if not info.get("is_eval_frame"):
                continue
            r = res[0]["img_bbox"] if "img_bbox" in res[0] else res[0]
            tok = info["navsim_token"]
            modes = np.asarray(r["plan_modes"], np.float32)
            if "raw" not in cap or "feat" not in cap or "cls" not in cap:
                raise RuntimeError(f"{tok}: rescore 또는 plan_cls_branch 미호출")
            raw, resc = cap["raw"][0], cap["resc"][0]
            cmd4, cmd = cmd_group(ds, info, data)
            if not np.allclose(cap["cls"][0, :, 0].reshape(3, 16)[cmd], raw, atol=1e-5, rtol=0):
                raise RuntimeError(f"{tok}: 마지막 plan_cls_branch 출력 ≠ 선택 logit")
            sel = int(np.argmax(resc))
            plan = np.asarray(r[ds.plan_key], np.float32)
            if not np.array_equal(modes[sel], plan):
                raise RuntimeError(f"{tok}: plan_modes[argmax] ≠ {ds.plan_key}")
            poses16 = np.stack([plan_lidar_to_ego_poses(mm, info["lidar2ego"]) for mm in modes])
            mine_sel[tok] = plan_lidar_to_ego_poses(plan, info["lidar2ego"])
            rec["tokens"].append(tok); rec["frame_tokens"].append(info["token"]); rec["cmd4"].append(cmd4); rec["cmd"].append(cmd)
            rec["modes16"].append(modes); rec["poses16"].append(poses16)
            rec["raw16"].append(raw); rec["resc16"].append(resc); rec["sel"].append(sel)
            rec["feat16"].append(cap["feat"][0].reshape(3, 16, -1)[cmd].astype(np.float16))
            rec["veto16"].append(resc <= SENT + 1.0); rec["last_layer"].append(cap["layer"])
            if (i + 1) % 4000 == 0:
                print(f"[ptq-final] 프레임 {i + 1}/{len(ds)} ({time.time() - t0:.0f}s)", flush=True)
    stats.update(infer_sec=time.time() - t0, n_frames=len(outputs), peak_allocated_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    if hooks:
        stats["test_uncalled_quantized"] = [k for k, (m, h) in hooks.items() if h.calls == 0]
        stats["test_zero_pass"] = {k: h.zero_pass for k, (m, h) in hooks.items() if h.zero_pass}
    stats["evaluate"] = ds.evaluate(outputs, jsonfile_prefix=str(out))   # → <out>/navsim_pred.pkl (NavsimDataset.evaluate, tools/test.py 와 같은 함수)
    pred_path = osp.realpath(out / "navsim_pred.pkl")
    pred = pickle.load(open(pred_path, "rb"))
    n_eq = sum(1 for t, v in mine_sel.items() if t in pred and np.array_equal(np.asarray(pred[t]), v))
    if n_eq != len(mine_sel) or set(pred) != set(mine_sel):
        raise RuntimeError(f"덤프 선택 궤적 ≠ navsim_pred.pkl: 일치 {n_eq}/{len(mine_sel)}, pkl {len(pred)}")
    chain = None
    if a.chain_ref:
        ref = pickle.load(open(a.chain_ref, "rb"))
        miss = set(pred) - set(ref)
        if miss or (a.limit_scenes == 0 and set(pred) != set(ref)):
            raise RuntimeError(f"체인 기준과 token 집합이 다르다(없는 것 {len(miss)})")
        d = np.array([np.abs(np.asarray(pred[t])[:, :2] - np.asarray(ref[t])[:, :2]).max() for t in pred])
        nid = sum(1 for t in pred if np.array_equal(np.asarray(pred[t]), np.asarray(ref[t])))
        chain = dict(ref=osp.abspath(a.chain_ref), n=len(pred), n_bit_identical=nid, traj_maxabs_max=float(d.max()),
                     traj_maxabs_median=float(np.median(d)), frac_changed_gt_1cm=float((d > 0.01).mean()))
        stats["chain_compare"] = chain
        print(f"[ptq-final] 체인 기준 대비: 비트 일치 {nid}/{len(pred)}, 궤적 최대 {d.max():.4f} m, 중앙 {np.median(d):.4f} m", flush=True)
        if a.require_chain_identical and nid != len(pred):
            json.dump(stats, open(out / "ptq_stats.json", "w"), indent=1, ensure_ascii=False, default=str)
            raise RuntimeError("--require-chain-identical: 체인 기준과 비트 단위로 다르다")
    z = {k: np.asarray(v) for k, v in rec.items()}
    for k in ("tokens", "frame_tokens", "last_layer"):
        z[k] = z[k].astype("U64")
    np.savez(out / "modes.tmp.npz", **z)
    os.replace(out / "modes.tmp.npz", out / "modes.npz")
    # apply_split.py(무수정)가 읽는 verify.json: 기준 = 이 실행의 navsim_pred.pkl(자기 일관성 검사)
    ver = dict(config=a.config, ckpt=osp.abspath(a.checkpoint), ref_pred=pred_path, ref_kind="self(this run navsim_pred.pkl)",
               ann_file=cfg.data.test.ann_file, ann_full=ann_full, limit_scenes=a.limit_scenes, n_eval=len(z["tokens"]), n_ref=len(pred),
               n_bit_identical=n_eq, all_bit_identical=n_eq == len(z["tokens"]), token_set_equal_ref=set(z["tokens"]) == set(pred),
               hooked=names, last_layers=sorted(set(z["last_layer"])), feature_capture="pre-quant input (prepend pre-hook)",
               cudnn_benchmark=torch.backends.cudnn.benchmark, daf_deterministic=det, seed=0, chain_compare=chain,
               tool="tools/quant/ptq_navsim_final_20261118.py", finished=time.strftime("%F %T"))
    (out / "verify.json").write_text(json.dumps(ver, ensure_ascii=False, indent=1))
    stats["finished"] = time.strftime("%F %T")
    json.dump(stats, open(out / "ptq_stats.json", "w"), indent=1, ensure_ascii=False, default=str)
    (out / "DONE").write_text(time.strftime("%F %T"))
    print(f"[ptq-final] 추론 {len(outputs)} 프레임 {stats['infer_sec']:.0f}s, 최대 할당 {stats['peak_allocated_gb']:.1f} GB → {out}", flush=True)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    main()
