# 수정(2026-12-02): splat 통일 사본(tools/splat_unify/navsim_dump/make_copies.py 로 생성) — splatP16 기록 추가. 원본: tools/navsim/epdms92/dump_eval_features_agent.py
# 신규(2026-11-30): NAVSIM EPDMS ≥ 92 3 단계(docs/navsim_epdms92_stage3_20261130.md §3) — dump_eval_features_map.py 사본 + 예측 에이전트(검출 상자·운동 예측) 기록만 추가. 미실행(사용자 승인 대기).
# 아래는 사본 원본의 머리말.
# 신규(2026-11-27): NAVSIM EPDMS ≥ 92 선택지 (1) — 아래 원본의 사본 + 예측 지도(온라인 지도 머리 출력) 기록만 추가. 추론·선택·기존 키는 원본과 같다.
# 원본: tools/navsim/headroom/dump_eval_features.py
# 수정(2026-11-17): 안전 판정 채점기(option B 수정안) 특징·라벨 입력 덤프 — 신규 파일(기존 소스 무수정, forward hook 만 사용).
"""dump_eval_modes.py 와 같은 평가 경로(test 파이프라인·batch 1·창 경계 뱅크 초기화·HIPAD_DAF_DETERMINISTIC=1·cudnn_benchmark=False·seed 0)로
navtrain 창을 추론하고, 모드별 특징을 더 저장한다.

창 집합(사전 고정): dump_eval_modes.write_ann 과 같은 후보(navtest 모양 4 프레임 창 ∧ navtrain 지표 캐시)를 sha256(navsim_token) 오름차순으로
  놓았을 때 --start 부터 --count 개. 보류 집합 = 0..4999(= tokens_5000.npz), 학습 집합 = 5000..34999. --heldout-tokens 와 겹치면(보류 집합이
  아닌데) 멈춘다. navtest·navhard 프레임 token 과 겹치면 멈춘다.
특징: head.onedecoder_head.plan_refine.{0..5}.plan_cls_branch 전부에 forward hook 을 달아 프레임마다 **마지막 호출**의 입력(align query,
  (1, 48, 256))과 출력(logit (1, 48, 1))을 잡는다. 마지막 호출 출력의 명령 묶음 16 logit 이 rescore 입력(원시 logit)과 같은지 프레임마다 단언
  (= 선택에 쓰인 바로 그 특징임을 확인). 모델 출력·선택은 바뀌지 않는다(hook 은 복사만).
산출(--out): chunk_XXXX.npz(창 --chunk 개씩, 각자 DONE 표식 chunk_XXXX.done — 재실행 시 끝난 덩어리는 건너뜀),
  모두 끝나면 modes.npz(score_modes.py 입력과 같은 키 + feat16 (n,16,256) fp16, veto16 (n,16) bool = rescore −999, last_layer) 와 manifest.json, DONE.
사용: source /home1/irteam/data-vol1/hipad_env.sh; HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 \
  python tools/navsim/headroom/dump_eval_features.py <config> <ckpt> --out <dir> --start 5000 --count 30000 --heldout-tokens <tokens_5000.npz>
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

HERE = Path("/home1/irteam/data-vol1/src/HiP-AD_refactor/tools/navsim/epdms92")   # 수정(2026-12-02): 사본 — 원본 폴더 기준
sys.path.insert(0, str(HERE.parent / "headroom"))   # 수정(2026-11-27): 사본 위치가 달라 원본 폴더(headroom)를 경로에 넣는다
import dump_eval_modes as DM  # noqa: E402  (ptq_fakequant·ptq_navsim 경로 등록 포함)

PN, F = DM.PN, DM.F
from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmdet.apis import set_random_seed  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.datasets import build_dataloader as build_dataloader_origin  # noqa: E402

SENT = -999.0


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


# 수정(2026-11-30): 예측 에이전트 기록 — 결과의 검출(boxes_3d (N,D) 라이다 좌표, scores_3d, labels_3d; 점수 내림차순)과
# 운동 예측(trajs_3d (N,M,T,2) 라이다 좌표 누적, trajs_score (N,M))을 상위 AGK 개 고정 길이로 저장. NC·TTC 후보 기하 특징·교차 어텐션 입력.
AGK = 64


def agent_record(r):
    for k in ("boxes_3d", "scores_3d", "labels_3d", "trajs_3d", "trajs_score"):
        if k not in r:
            raise RuntimeError(f"결과에 에이전트 키 {k} 없음: {sorted(r.keys())}")
    b = np.asarray(r["boxes_3d"], np.float32); s = np.asarray(r["scores_3d"], np.float32); lab = np.asarray(r["labels_3d"], np.int64)
    tj = np.asarray(r["trajs_3d"], np.float32); ts = np.asarray(r["trajs_score"], np.float32)
    if b.ndim != 2 or len(b) != len(s) or len(s) != len(lab) or tj.shape[0] != len(s) or ts.shape[:2] != tj.shape[:2]:
        raise RuntimeError(f"에이전트 출력 모양 이상 {b.shape} {s.shape} {lab.shape} {tj.shape} {ts.shape}")
    if len(s) > 1 and not np.all(np.diff(s) <= 1e-7):
        raise RuntimeError("검출 점수가 내림차순이 아니다")
    n = min(AGK, len(s))
    B = np.zeros((AGK, b.shape[1]), np.float32); S = np.zeros(AGK, np.float32); L = -np.ones(AGK, np.int64)
    TJ = np.zeros((AGK,) + tj.shape[1:], np.float32); TS = np.zeros((AGK,) + ts.shape[1:], np.float32)
    B[:n], S[:n], L[:n], TJ[:n], TS[:n] = b[:n], s[:n], lab[:n], tj[:n], ts[:n]
    return B, S, L, TJ, TS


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


def select_windows(cfg, start, count, metric_cache, heldout):
    src = cfg.data.train.ann_file
    infos, meta = PN.load_pkl(src)
    if meta.get("kind") != "train_hist" or "navtrain" not in osp.basename(src):
        raise ValueError(f"navtrain(train_hist) 만: {src}")
    wins = DM.all_windows(infos)
    cache = DM.metric_cache_tokens(metric_cache)
    wins = [w for w in wins if infos[w[-1]]["navsim_token"] in cache]
    wins.sort(key=lambda w: DM.token_hash(infos[w[-1]]["navsim_token"]))
    if start + count > len(wins):
        raise RuntimeError(f"후보 {len(wins)} < {start + count}")
    pick = wins[start:start + count]
    toks = [infos[w[-1]]["navsim_token"] for w in pick]
    if heldout is not None:
        ho_list = [str(t) for t in np.load(heldout)["tokens"]]
        ho = set(ho_list)
        if start == 0:
            m = min(len(toks), len(ho_list))
            if toks[:m] != ho_list[:m]:
                raise RuntimeError("start=0 인데 첫 창들이 보류 token 목록과 다르다")
        elif ho & set(toks):
            raise RuntimeError(f"학습 창이 보류 token {len(ho & set(toks))} 개와 겹친다")
    ev, srcs = PN.eval_frame_tokens(cfg)
    leak = {infos[i]["token"] for w in pick for i in w} & ev
    if leak:
        raise RuntimeError(f"평가 분할(navtest/navhard) 프레임 token {len(leak)} 개 — 사용 금지")
    return infos, meta, pick, dict(src=src, start=start, count=count, n_candidates=len(wins), leak_checked_against=srcs,
                                   rule="navtest 모양 4 프레임 창 ∧ navtrain 지표 캐시 → sha256(navsim_token) 오름차순 [start, start+count)")


def write_chunk_ann(infos, meta, wins, base_idx, path):
    out = []
    for k, w in enumerate(wins):
        for i in w:
            x = dict(infos[i])
            x["scene_token"] = f"headroom#{base_idx + k:05d}"
            x["src_scene_token"] = infos[i]["scene_token"]
            if i != w[-1]:
                x["is_eval_frame"] = False
                x["navsim_token"] = None
            out.append(x)
    m = dict(meta)
    m.update(eval_tokens=[infos[w[-1]]["navsim_token"] for w in wins], num_scenes=len(wins), partial=True)
    with open(path, "wb") as f:
        pickle.dump(dict(infos=out, metadata=m), f)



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
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--chunk", type=int, default=2500)
    ap.add_argument("--heldout-tokens", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--metric-cache", default="/home1/irteam/data-vol1/datasets/navsim/exp/metric_cache_navtrain")
    ap.add_argument("--max-gpu-gb", type=float, default=30.0)
    a = ap.parse_args()
    dev = os.environ.get("CUDA_VISIBLE_DEVICES")
    # 수정(2026-11-17): 사용자 허가(11-17 오후, GPU0·1·3 유휴) — HEADROOM_ALLOW_GPU=<번호> 로 GPU1·3 도 명시 허용. GPU2(B2D)는 항상 금지
    ok = (dev == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1") or (dev in ("1", "3") and os.environ.get("HEADROOM_ALLOW_GPU") == dev)
    ok = ok or (dev == "2" and os.environ.get("EPDMS92_ALLOW_GPU2") == "1")   # 수정(2026-11-27): 선택지 (3) — B2D fold A 종료 뒤 대기기가 켜는 명시 스위치일 때만 GPU2
    if not ok:
        raise SystemExit(f"GPU{dev} 불허 — GPU0 은 HIPAD_ALLOW_GPU0=1, GPU1·3 은 HEADROOM_ALLOW_GPU=<번호>; GPU2 금지")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요")
    if a.workers > 10:
        raise SystemExit("데이터 워커 ≤ 10(프로세스당 상한)")
    os.chdir(DM.ROOT)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"[완료] {out}"); return
    if a.max_gpu_gb > 0:
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_gb * 2 ** 30 / tot), 0)
    cfg = Config.fromfile(a.config)
    F.import_plugin(cfg)
    torch.backends.cudnn.benchmark = False
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", None)
    set_random_seed(0, deterministic=False)
    infos, meta, pick, sel_info = select_windows(cfg, a.start, a.count, a.metric_cache, a.heldout_tokens)

    model = F.build_model(cfg, a.checkpoint)
    PN.check_reset_on_scene(model)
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
    hooks = []
    names = []
    for n, mod in model.named_modules():
        if n.startswith("head.onedecoder_head.plan_refine.") and n.endswith(".plan_cls_branch"):
            names.append(n)

            def hk(m, inp, outp, _n=n):
                cap["feat"] = inp[0].detach().float().cpu().numpy().copy()
                cap["cls"] = outp.detach().float().cpu().numpy().copy()
                cap["layer"] = _n
                cap["calls"] = cap.get("calls", 0) + 1
            hooks.append(mod.register_forward_hook(hk))
    if len(names) == 0:
        raise RuntimeError("plan_cls_branch 모듈을 찾지 못했다")
    dp = MMDataParallel(model.cuda(), device_ids=[0])
    from projects.mmdet3d_plugin.models.loader.navsim.dataset import plan_lidar_to_ego_poses  # noqa: E402
    nch = (len(pick) + a.chunk - 1) // a.chunk
    t0 = time.time()
    for c in range(nch):
        cp = out / f"chunk_{c:04d}.npz"
        if (out / f"chunk_{c:04d}.done").exists():
            continue
        wins = pick[c * a.chunk:(c + 1) * a.chunk]
        ann = out / f"chunk_{c:04d}_ann.pkl"
        write_chunk_ann(infos, meta, wins, a.start + c * a.chunk, ann)
        ds = build_dataset(PN.navtrain_dataset_cfg(cfg, str(ann)))
        dl = build_dataloader_origin(ds, samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
        rec = {k: [] for k in ("tokens", "splatP16", "frame_tokens", "cmd4", "cmd", "modes16", "poses16", "raw16", "resc16", "sel", "feat16", "veto16",
                               "last_layer", "map_pts", "map_scores", "map_labels", "lidar2ego",
                               "ag_boxes", "ag_scores", "ag_labels", "ag_trajs", "ag_traj_scores")}   # 수정(2026-11-30): 에이전트 키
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
                modes = np.asarray(r["plan_modes"], np.float32)
                if "raw" not in cap or "feat" not in cap:
                    raise RuntimeError(f"{info['navsim_token']}: rescore 또는 plan_cls_branch 미호출")
                raw, resc = cap["raw"][0], cap["resc"][0]
                cmd4, cmd = cmd_group(ds, info, data)   # 수정(2026-11-17): 데이터셋 NAV2CMD3 사상(미상 3 → 직진 1). #이전 cmd = argmax(driving_command)
                cls48 = cap["cls"][0, :, 0]
                if cls48.shape != (48,) or not np.allclose(cls48.reshape(3, 16)[cmd], raw, atol=1e-5, rtol=0):
                    raise RuntimeError(f"{info['navsim_token']}: 마지막 plan_cls_branch 출력이 선택에 쓰인 logit 과 다르다")
                sel = int(np.argmax(resc))
                if not np.array_equal(modes[sel], np.asarray(r["plan_temp_2hz"], np.float32)):
                    raise RuntimeError(f"{info['navsim_token']}: 선택 궤적 불일치")
                feat = cap["feat"][0].reshape(3, 16, -1)[cmd]
                rec["tokens"].append(info["navsim_token"]); rec["frame_tokens"].append(info["token"]); rec["cmd4"].append(cmd4); rec["cmd"].append(cmd)
                rec["modes16"].append(modes)
                rec["poses16"].append(np.stack([plan_lidar_to_ego_poses(m, info["lidar2ego"]) for m in modes]))
                rec["raw16"].append(raw); rec["resc16"].append(resc); rec["sel"].append(sel); rec["splatP16"].append(cap["splatP"][0])   # 수정(2026-12-02)
                rec["feat16"].append(feat.astype(np.float16)); rec["veto16"].append(resc <= SENT + 1.0)
                rec["last_layer"].append(cap["layer"])
                mv, ms, ml, l2e = map_record(r, info)   # 수정(2026-11-27): 예측 지도
                rec["map_pts"].append(mv.astype(np.float16)); rec["map_scores"].append(ms); rec["map_labels"].append(ml); rec["lidar2ego"].append(l2e)
                ab, asc, al, atj, ats = agent_record(r)   # 수정(2026-11-30): 예측 에이전트
                rec["ag_boxes"].append(ab); rec["ag_scores"].append(asc); rec["ag_labels"].append(al)
                rec["ag_trajs"].append(atj.astype(np.float16)); rec["ag_traj_scores"].append(ats)
        z = {k: np.asarray(v) for k, v in rec.items()}
        for k in ("tokens", "frame_tokens", "last_layer"):
            z[k] = z[k].astype("U64")
        if len(z["tokens"]) != len(wins):
            raise RuntimeError(f"덩어리 {c}: 평가 프레임 {len(z['tokens'])} ≠ 창 {len(wins)}")
        np.savez(out / f"chunk_{c:04d}.tmp.npz", **z)
        os.replace(out / f"chunk_{c:04d}.tmp.npz", cp)
        (out / f"chunk_{c:04d}.done").write_text(time.strftime("%F %T"))
        print(f"[덩어리] {c + 1}/{nch} 창 {len(wins)} 누적 {time.time() - t0:.0f}s, 마지막 층 {set(z['last_layer'])}", flush=True)
    parts = [np.load(out / f"chunk_{c:04d}.npz") for c in range(nch)]
    z = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
    np.savez(out / "modes.tmp.npz", **z)
    os.replace(out / "modes.tmp.npz", out / "modes.npz")
    man = dict(config=a.config, ckpt=osp.abspath(a.checkpoint), selection=sel_info, n=len(z["tokens"]), chunk=a.chunk,
               hooked=names, feature="plan_cls_branch 마지막 호출 입력(align query), 명령 묶음 16 × 256, fp16",
               cudnn_benchmark=False, daf_deterministic=True, seed=0, seconds_this_run=time.time() - t0,
               tool="tools/navsim/epdms92/dump_eval_features_agent.py", map_topk=MAPK, agent_topk=AGK, finished=time.strftime("%F %T"))
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    (out / "DONE").write_text(time.strftime("%F %T"))
    print(f"[완료] {out}: {len(z['tokens'])} 창", flush=True)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    main()
