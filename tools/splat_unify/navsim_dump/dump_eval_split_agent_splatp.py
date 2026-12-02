# 수정(2026-12-02): splat 통일 사본(tools/splat_unify/navsim_dump/make_copies.py 로 생성) — splatP16 기록 추가. 원본: tools/navsim/epdms92/dump_eval_split_agent.py
# 신규(2026-12-01): NAVSIM EPDMS ≥ 91 navtest·navhard 적용(docs/navsim_epdms91_20261130.md §5) — dump_eval_split_map.py 사본 + 예측 에이전트 기록만 추가
#   (dump_eval_features_agent.agent_record 와 같은 함수). 추론·선택·기존 키·검증은 원본과 같다. 아래는 사본 원본의 머리말.
# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 선택지 (1) — 아래 원본의 사본 + 예측 지도(온라인 지도 머리 출력) 기록만 추가. 추론·선택·기존 키는 원본과 같다.
# 원본: tools/navsim/safety_scorer/dump_eval_split.py
# 수정(2026-11-17): 안전 판정 필터의 navtest·navhard 적용 1 단계 — 신규 파일(기존 소스 무수정, forward hook 만).
"""평가 체인(tools/test.py)과 **같은 경로**로 config 의 data.test(ann_file 그대로 = navtest 또는 navhard two-stage)를 추론하면서
평가 프레임마다 16 모드 궤적·특징·logit 을 덤프하고, 선택 궤적이 체인이 만든 기준 navsim_pred.pkl 과 **비트 단위로 같은지** 전 token 검사한다.
tools/test.py 와 같게 한 것: Config.fromfile(+ --cfg-options cudnn_benchmark=False 와 같은 값), plugin import, cfg.model.pretrained=None,
  data.test.test_mode=True, samples_per_gpu=1, set_random_seed(0, deterministic=False), build_dataset(cfg.data.test),
  mmdet build_dataloader(samples_per_gpu=1, workers_per_gpu=W, dist=False, shuffle=False), build_detector(test_cfg) + wrap_fp16_model(fp16 cfg 있으면)
  + load_checkpoint(map_location=cpu) + MMDataParallel(device 0), model(return_loss=False, rescale=True, **data) 순차 호출.
  (fuse_conv_bn 미사용 — 체인도 안 씀.) 워커 수는 결과에 영향 없음(순서 고정 데이터 로더).
캡처(값 불변, 복사만): plan_decoder.rescore 입력·출력, 마지막 plan_cls_branch 호출 입력(특징)·출력 — 마지막 출력의 명령 묶음 16 logit 이 rescore 입력과
  같은지 프레임마다 단언(dump_eval_features.py 와 같은 검사).
검증: 선택 궤적 → plan_lidar_to_ego_poses(NavsimDataset.collect_navsim_predictions 와 같은 함수) → 기준 pkl 의 같은 token 값과 np.array_equal.
  하나라도 다르면 즉시 실패. 기준 pkl 의 token 집합 ⊇ 덤프 token(부분 실행 --limit-scenes 는 앞 N 장면) 이고 전체 실행이면 같음을 단언.
산출(--out, 새 폴더): modes.npz(tokens, frame_tokens, cmd4(원시 4-way), cmd(모델 3 묶음), modes16, poses16, raw16, resc16, sel, feat16, veto16, last_layer), verify.json, DONE.
사용: HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=<0|1|3> [HIPAD_ALLOW_GPU0=1 | HEADROOM_ALLOW_GPU=<1|3>] \
  python tools/navsim/safety_scorer/dump_eval_split.py <config> <ckpt> --ref-pred <navsim_pred.pkl> --out <dir> [--limit-scenes 50]
"""
import argparse
import json
import os
import os.path as osp
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(osp.abspath(__file__)).parents[3]
sys.path.insert(0, str(ROOT / "tools" / "quant"))
import ptq_fakequant as F  # noqa: E402  (저장소 경로 등록)
import ptq_navsim as PN  # noqa: E402

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmdet.apis import set_random_seed  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.datasets import build_dataloader as build_dataloader_origin  # noqa: E402

SENT = -999.0
sys.path.insert(0, str(ROOT / "tools" / "navsim" / "epdms92"))
from dump_eval_features_agent import agent_record, AGK  # noqa: E402  수정(2026-12-01): 사슬 창 덤프와 같은 에이전트 기록 함수


# 수정(2026-11-27): 예측 지도 기록 — 결과의 지도 머리 출력(vectors (P,2) 라이다 좌표 m, scores, labels; topk 라 점수 내림차순)을 상위 MAPK 개 고정 길이로 저장.
MAPK = 64


def map_record(r, info):
    for k in ("vectors", "scores", "labels"):
        if k not in r:
            raise RuntimeError(f"결과에 지도 키 {k} 없음: {sorted(r.keys())}")
    v = np.asarray(r["vectors"], np.float32)
    s = np.asarray(r["scores"], np.float32)
    lab = np.asarray(r["labels"], np.int64)
    if v.ndim != 3 or v.shape[0] != len(s) or len(s) != len(lab):
        raise RuntimeError(f"지도 출력 모양 이상 {v.shape} {s.shape} {lab.shape}")
    if len(s) > 1 and not np.all(np.diff(s) <= 1e-7):
        raise RuntimeError("지도 점수가 내림차순이 아니다")
    n = min(MAPK, len(s))
    V = np.zeros((MAPK,) + v.shape[1:], np.float32); S = np.zeros(MAPK, np.float32); L = -np.ones(MAPK, np.int64)
    V[:n], S[:n], L[:n] = v[:n], s[:n], lab[:n]
    return V, S, L, np.asarray(info["lidar2ego"], np.float64)


def cmd_group(ds, info, data):
    """수정(2026-11-17): 명령 묶음 색인 — 모델이 실제로 쓰는 값. 원시 driving_command 는 4-way(0 왼, 1 직진, 2 오른, 3 미상)이고
    데이터셋(dataset_v2_teacher.NavsimTeacherDataset.get_ann_info, command_groups == 3)이 NAV2CMD3 = {0:0, 1:1, 2:2, 3:1} 로 3 묶음에 사상한다.
    #이전 cmd = argmax(driving_command) — 미상(3) 프레임에서 reshape(3,16)[3] IndexError(navhard·navtest). 데이터셋의 사상을 그대로 쓰고,
    모델 입력 텐서(data["gt_ego_fut_cmd"], plan_decoder.select 가 argmax 하는 값)와 같은지 단언한다. → (원시 4-way, 묶음)."""
    if getattr(ds, "command_groups", None) != 3 or not hasattr(type(ds), "NAV2CMD3"):
        raise RuntimeError(f"command_groups={getattr(ds, 'command_groups', None)} — 3 묶음 사상 가정 위반")
    raw4 = int(np.argmax(info["driving_command"]))
    grp = int(type(ds).NAV2CMD3[raw4])
    g = data["gt_ego_fut_cmd"]
    while not torch.is_tensor(g):
        g = g.data if hasattr(g, "data") else g[0]
    g = g.reshape(-1, g.shape[-1])[0]
    if g.shape[-1] != 3 or int(torch.argmax(g)) != grp:
        raise RuntimeError(f"{info.get('navsim_token')}: 모델 입력 명령 {g.tolist()} ≠ 사상 묶음 {grp} (원시 {raw4})")
    return raw4, grp



def _splatP(pdec, plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, *rest):   # 수정(2026-12-02): splat 통일
    import importlib
    b = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) else "projects.mmdet3d_plugin"
    sh = importlib.import_module(b + ".models.common.splat_rescore_shared")
    with torch.no_grad():
        Pm, _ = sh.splat_occupancy(plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, ego_size=pdec.ego_size,
                                   ego_start_yaw=pdec.ego_start_yaw, ego_offset=pdec.rescore_ego_offset, dt=0.5,
                                   sigma_v=sh.SHARED["sigma_v"])
    return Pm.detach().float().cpu().numpy().copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("--ref-pred", required=True, help="같은 config·ckpt 로 체인이 만든 navsim_pred.pkl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-scenes", type=int, default=0, help=">0: data.test 앞 N 장면(장면 = 연속 4 프레임)만 — 스모크")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--scene-subset", default=None, help="수정(2026-11-17): 스모크 전용 — 장면 token 목록(txt). config ann_file 에서 그 장면들(각 4 프레임, 원래 순서)만 뽑은 info 로 실행")
    a = ap.parse_args()
    dev = os.environ.get("CUDA_VISIBLE_DEVICES")
    ok = (dev == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1") or (dev in ("1", "3") and os.environ.get("HEADROOM_ALLOW_GPU") == dev)
    ok = ok or (dev == "2" and os.environ.get("EPDMS92_ALLOW_GPU2") == "1")   # 수정(2026-11-27): 선택지 (3) — B2D fold A 종료 뒤 대기기가 켜는 명시 스위치일 때만 GPU2
    if not ok:
        raise SystemExit(f"GPU{dev} 불허(GPU0: HIPAD_ALLOW_GPU0=1, GPU1·3: HEADROOM_ALLOW_GPU=<번호>, GPU2 금지)")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요")
    if a.workers > 10:
        raise SystemExit("워커 ≤ 10")
    os.chdir(ROOT)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} 가 비어 있지 않다(덮어쓰지 않음)")
    out.mkdir(parents=True, exist_ok=True)

    cfg = Config.fromfile(a.config)
    cfg.merge_from_dict({"cudnn_benchmark": False})            # 체인 EVAL_EXTRA(cudnn_benchmark=False)와 같음
    F.import_plugin(cfg)
    torch.backends.cudnn.benchmark = bool(cfg.get("cudnn_benchmark", False))
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", None)
    set_random_seed(0, deterministic=False)
    if cfg.get("work_dir", None) is None:
        cfg.work_dir = osp.join("./work_dirs", osp.splitext(osp.basename(a.config))[0])
    cfg.data.test.work_dir = cfg.work_dir
    ann_full = cfg.data.test.ann_file
    if a.limit_scenes > 0 and a.scene_subset:
        raise SystemExit("--limit-scenes 와 --scene-subset 은 함께 쓰지 않는다")
    if a.limit_scenes > 0:
        cfg.data.test.ann_file = PN.write_test_subset(ann_full, a.limit_scenes, str(out / f"first{a.limit_scenes}.pkl"))
    if a.scene_subset:   # 장면 = 연속 4 프레임, 장면 경계에서 뱅크 초기화 → 장면 부분집합의 결과는 전체 실행의 그 장면 결과와 같아야 한다(비트 검사로 확인)
        want = set(open(a.scene_subset).read().split())
        full_d = pickle.load(open(ann_full, "rb"))
        sub = [x for x in full_d["infos"] if x["scene_token"] in want]
        if len(sub) != 4 * len(want):
            raise SystemExit(f"장면 부분집합 모양 이상: 프레임 {len(sub)}, 장면 {len(want)}")
        m = dict(full_d["metadata"]); m.update(eval_tokens=[x["navsim_token"] for x in sub if x.get("is_eval_frame")], num_scenes=len(want), partial=True)
        sp = str(out / "scene_subset.pkl")
        pickle.dump(dict(infos=sub, metadata=m), open(sp, "wb"))
        cfg.data.test.ann_file = sp
    ref = pickle.load(open(a.ref_pred, "rb"))
    ds = build_dataset(cfg.data.test)
    dl = build_dataloader_origin(ds, samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    model = F.build_model(cfg, a.checkpoint)
    pdec = model.head.onedecoder_head.plan_decoder
    if pdec.rescore_mode != "box" or not pdec.with_rescore or list(pdec.anchor_types) != [("temp", "2hz")]:
        raise RuntimeError("가정 위반(rescore box·temp 2hz)")
    cap = {}
    orig = pdec.rescore

    def wrapped(plan_cls, *args, **kw):
        cap["raw"] = plan_cls.detach().float().cpu().numpy().copy()
        r = orig(plan_cls, *args, **kw)
        cap["resc"] = r[0].detach().float().cpu().numpy().copy()
        cap["splatP"] = _splatP(pdec, *args)   # 수정(2026-12-02): splat 통일 — 같은 입력의 공유 splat 점유
        return r
    pdec.rescore = wrapped
    names = []
    for n, mod in model.named_modules():
        if n.startswith("head.onedecoder_head.plan_refine.") and n.endswith(".plan_cls_branch"):
            names.append(n)

            def hk(m, inp, outp, _n=n):
                cap["feat"] = inp[0].detach().float().cpu().numpy().copy()
                cap["cls"] = outp.detach().float().cpu().numpy().copy()
                cap["layer"] = _n
            mod.register_forward_hook(hk)
    dp = MMDataParallel(model.cuda(), device_ids=[0])
    from projects.mmdet3d_plugin.models.loader.navsim.dataset import plan_lidar_to_ego_poses  # noqa: E402
    rec = {k: [] for k in ("tokens", "splatP16", "frame_tokens", "cmd4", "cmd", "modes16", "poses16", "raw16", "resc16", "sel", "feat16", "veto16", "last_layer",
                                                "map_pts", "map_scores", "map_labels", "lidar2ego",
                                                "ag_boxes", "ag_scores", "ag_labels", "ag_trajs", "ag_traj_scores")}   # 수정(2026-12-01): 에이전트 키
    n_eq = 0
    t0 = time.time()
    with torch.no_grad():
        for i, data in enumerate(dl):
            cap.clear()
            res = dp(return_loss=False, rescale=True, **data)
            info = ds.data_infos[i]
            if data["img_metas"].data[0][0]["token"] != info["token"]:
                raise RuntimeError(f"순서 불일치 {i}")
            if not info.get("is_eval_frame"):
                continue
            r = res[0]["img_bbox"] if "img_bbox" in res[0] else res[0]
            tok = info["navsim_token"]
            modes = np.asarray(r["plan_modes"], np.float32)
            if "raw" not in cap or "feat" not in cap:
                raise RuntimeError(f"{tok}: rescore 또는 plan_cls_branch 미호출")
            raw, resc = cap["raw"][0], cap["resc"][0]
            cmd4, cmd = cmd_group(ds, info, data)   # 수정(2026-11-17): 데이터셋 NAV2CMD3 사상(미상 3 → 직진 1). #이전 cmd = argmax(driving_command)
            if not np.allclose(cap["cls"][0, :, 0].reshape(3, 16)[cmd], raw, atol=1e-5, rtol=0):
                raise RuntimeError(f"{tok}: 마지막 plan_cls_branch 출력 ≠ 선택 logit")
            sel = int(np.argmax(resc))
            plan = np.asarray(r[ds.plan_key], np.float32)
            if not np.array_equal(modes[sel], plan):
                raise RuntimeError(f"{tok}: plan_modes[argmax] ≠ {ds.plan_key}")
            poses16 = np.stack([plan_lidar_to_ego_poses(m, info["lidar2ego"]) for m in modes])
            mine = plan_lidar_to_ego_poses(plan, info["lidar2ego"])
            if tok not in ref or not np.array_equal(np.asarray(ref[tok]), mine) or not np.array_equal(poses16[sel], mine):
                raise RuntimeError(f"{tok}: 기준 navsim_pred.pkl 과 선택 궤적이 비트 단위로 다르다")
            n_eq += 1
            rec["tokens"].append(tok); rec["frame_tokens"].append(info["token"]); rec["cmd4"].append(cmd4); rec["cmd"].append(cmd)
            rec["modes16"].append(modes); rec["poses16"].append(poses16)
            rec["raw16"].append(raw); rec["resc16"].append(resc); rec["sel"].append(sel); rec["splatP16"].append(cap["splatP"][0])   # 수정(2026-12-02)
            rec["feat16"].append(cap["feat"][0].reshape(3, 16, -1)[cmd].astype(np.float16))
            rec["veto16"].append(resc <= SENT + 1.0); rec["last_layer"].append(cap["layer"])
            mv, ms, ml, l2e = map_record(r, info)   # 수정(2026-11-27): 예측 지도
            rec["map_pts"].append(mv.astype(np.float16)); rec["map_scores"].append(ms); rec["map_labels"].append(ml); rec["lidar2ego"].append(l2e)
            ab, asc, al, atj, ats = agent_record(r)   # 수정(2026-12-01): 예측 에이전트
            rec["ag_boxes"].append(ab); rec["ag_scores"].append(asc); rec["ag_labels"].append(al)
            rec["ag_trajs"].append(atj.astype(np.float16)); rec["ag_traj_scores"].append(ats)
            if (i + 1) % 4000 == 0:
                print(f"[덤프] 프레임 {i + 1}/{len(ds)}, 평가 {n_eq} 비트 일치 ({time.time() - t0:.0f}s)", flush=True)
    full = a.limit_scenes == 0 and not a.scene_subset
    if full and set(rec["tokens"]) != set(ref):
        raise RuntimeError(f"전체 실행인데 token 집합이 기준과 다르다: 덤프 {len(rec['tokens'])}, 기준 {len(ref)}")
    z = {k: np.asarray(v) for k, v in rec.items()}
    for k in ("tokens", "frame_tokens", "last_layer"):
        z[k] = z[k].astype("U64")
    np.savez(out / "modes.tmp.npz", **z)
    os.replace(out / "modes.tmp.npz", out / "modes.npz")
    ver = dict(config=a.config, ckpt=osp.abspath(a.checkpoint), ref_pred=osp.abspath(a.ref_pred), ann_file=cfg.data.test.ann_file,
               ann_full=ann_full, limit_scenes=a.limit_scenes, n_eval=len(z["tokens"]), n_ref=len(ref), n_bit_identical=n_eq,
               all_bit_identical=n_eq == len(z["tokens"]), token_set_equal_ref=(set(z["tokens"]) == set(ref)) if full else None,
               hooked=names, last_layers=sorted(set(z["last_layer"])), cudnn_benchmark=torch.backends.cudnn.benchmark,
               daf_deterministic=True, seed=0, seconds=time.time() - t0, tool="tools/navsim/epdms92/dump_eval_split_agent.py", map_topk=MAPK, agent_topk=AGK,
               finished=time.strftime("%F %T"))
    (out / "verify.json").write_text(json.dumps(ver, ensure_ascii=False, indent=1))
    (out / "DONE").write_text(time.strftime("%F %T"))
    print(json.dumps(ver, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    main()
