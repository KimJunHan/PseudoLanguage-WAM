# 수정(2026-11-16): 선택 여유(headroom) 진단 — 신규 파일(기존 파일 무수정). 사용자 승인 목표(11-16) "최종 NAVSIM 모델의 선택 여유 측정".
"""navtrain 고정 부분집합에서 **평가 경로 그대로**(tools/test.py 와 같은 test 파이프라인·batch 1·장면 창 경계 뱅크 초기화,
HIPAD_DAF_DETERMINISTIC=1, cudnn_benchmark=False, set_random_seed(0)) 추론하고, 명령으로 고른 묶음의 16 모드 궤적·원시 분류 logit·
rescore 후 logit·선택 모드를 저장한다. navtest·navhard 는 쓰지 않는다(프레임 token 교집합이 있으면 멈춤).

부분집합 규칙(사전 고정): navtrain(train_hist) 의 평가 프레임 중 navtest 와 같은 모양의 창(같은 로그 장면·연속 frame_index·0.5 s 간격
  과거 3 + 현재)을 가지며 navtrain 지표 캐시가 있는 것 전부 → navsim_token 의 sha256 앞 8 바이트(>>1) 오름차순 첫 N 개(rollout.token_hash 와 같은 해시).
  창마다 scene_token = "headroom#번호" 로 바꿔 모델의 reset_bank_on_scene_change 가 navtest 처럼 창 경계에서 시간 뱅크를 비운다(ptq_navsim 과 같은 방식).
캡처: plan_decoder.rescore 를 감싸 입력(원시 logit, 명령 묶음 16)과 출력(rescore 후 logit)을 복사한다(값 불변). 16 모드 궤적은 decode 의
  plan_modes(명령 묶음 누적 궤적, 라이다 프레임). 선택 궤적 plan_temp_2hz 가 plan_modes[argmax rescore] 와 같은지 프레임마다 단언.
산출(--out 폴더): ann_headroom.pkl(창 info), modes.npz(tokens, frame_tokens, cmd, modes16 (n,16,8,2) 라이다, poses16 (n,16,8,3) NAVSIM ego
  — NavsimDataset.collect_navsim_predictions 와 같은 plan_lidar_to_ego_poses 변환, raw16, resc16, sel, rescored(bool)), manifest.json, DONE.
사용: source /home1/irteam/data-vol1/hipad_env.sh; HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 \
  python tools/navsim/headroom/dump_eval_modes.py <config> <ckpt> --out <dir> --n 5000
"""
import argparse
import hashlib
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

WIN = 4


def token_hash(s):  # tools/navsim/grpo/rollout.token_hash 와 같은 식
    return int.from_bytes(hashlib.sha256(str(s).encode()).digest()[:8], "little") >> 1


def metric_cache_tokens(cache_dir):  # rollout.metric_cache_tokens 와 같은 규칙
    md = Path(cache_dir) / "metadata"
    csvs = sorted(p for p in md.iterdir() if p.suffix == ".csv")
    if len(csvs) != 1:
        raise RuntimeError(f"{md}: metadata csv 가 정확히 1개여야 한다({len(csvs)})")
    return {r.split("/")[-2] for r in csvs[0].read_text().splitlines()[1:]}


def all_windows(infos):
    """ptq_navsim.navtrain_windows 의 후보 조건과 같다(무작위 추출 없이 전부)."""
    out = []
    for i, x in enumerate(infos):
        if not x.get("is_eval_frame") or i < WIN - 1:
            continue
        w = list(range(i - WIN + 1, i + 1))
        if any(infos[j]["scene_token"] != x["scene_token"] for j in w):
            continue
        fi = [infos[j]["frame_index_in_log"] for j in w]
        ts = np.diff([infos[j]["timestamp"] for j in w]) / 1e6
        if any(b - a != 1 for a, b in zip(fi, fi[1:])) or not np.all((ts > 0.4) & (ts < 0.6)):
            continue
        out.append(w)
    return out


def write_ann(cfg, n, metric_cache, out_path):
    src = cfg.data.train.ann_file
    infos, meta = PN.load_pkl(src)
    if meta.get("kind") != "train_hist" or "navtrain" not in osp.basename(src):
        raise ValueError(f"navtrain(train_hist) 만: {src}")
    n_eval = sum(1 for x in infos if x.get("is_eval_frame"))
    wins = all_windows(infos)
    cache = metric_cache_tokens(metric_cache)
    wins_c = [w for w in wins if infos[w[-1]]["navsim_token"] in cache]
    wins_c.sort(key=lambda w: token_hash(infos[w[-1]]["navsim_token"]))
    if len(wins_c) < n:
        raise RuntimeError(f"후보 {len(wins_c)} < {n}")
    pick = wins_c[:n]
    ev, srcs = PN.eval_frame_tokens(cfg)
    leak = {infos[i]["token"] for w in pick for i in w} & ev
    if leak:
        raise RuntimeError(f"평가 분할(navtest/navhard) 프레임 token {len(leak)} 개가 섞였다 — 사용 금지")
    out = []
    for k, w in enumerate(pick):
        for i in w:
            x = dict(infos[i])
            x["scene_token"] = f"headroom#{k:05d}"
            x["src_scene_token"] = infos[i]["scene_token"]
            if i != w[-1]:   # navtest 창과 같게: 과거 3 프레임은 평가 프레임 아님(navtrain 에선 이웃 창의 현재 프레임일 수 있음)
                x["is_eval_frame"] = False
                x["navsim_token"] = None
            out.append(x)
    m = dict(meta)
    m.update(eval_tokens=[infos[w[-1]]["navsim_token"] for w in pick], num_scenes=n, partial=True,
             headroom=dict(src=src, n=n, rule="navtest 모양 4 프레임 창 ∧ navtrain 지표 캐시 → sha256(navsim_token) 오름차순 첫 N",
                           n_eval_frames=n_eval, n_window_candidates=len(wins), n_with_cache=len(wins_c), leak_checked_against=srcs))
    with open(out_path, "wb") as f:
        pickle.dump(dict(infos=out, metadata=m), f)
    return m["headroom"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--ann", default=None, help="이미 만든 ann_headroom.pkl 재사용(두 모델이 같은 창을 쓰게)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--metric-cache", default="/home1/irteam/data-vol1/datasets/navsim/exp/metric_cache_navtrain")
    ap.add_argument("--max-gpu-gb", type=float, default=30.0)
    a = ap.parse_args()
    dev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if dev != "0" or os.environ.get("HIPAD_ALLOW_GPU0") != "1":
        raise SystemExit("이 진단은 GPU0(HIPAD_ALLOW_GPU0=1)에서만 — GPU1·2·3 은 다른 작업 중")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(평가 체인과 같은 결정적 커널)")
    os.chdir(ROOT)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"[완료] {out}"); return
    if a.max_gpu_gb > 0:
        tot = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gpu_gb * 2 ** 30 / tot), 0)

    cfg = Config.fromfile(a.config)
    F.import_plugin(cfg)
    torch.backends.cudnn.benchmark = False      # 체인 평가 EVAL_EXTRA cudnn_benchmark=False
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", None)
    set_random_seed(0, deterministic=False)     # tools/test.py 기본(seed 0)

    ann = a.ann or str(out / "ann_headroom.pkl")
    sel_info = None
    if a.ann is None:
        sel_info = write_ann(cfg, a.n, a.metric_cache, ann)
    dcfg = PN.navtrain_dataset_cfg(cfg, ann)
    ds = build_dataset(dcfg)
    dl = build_dataloader_origin(ds, samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    model = F.build_model(cfg, a.checkpoint)
    PN.check_reset_on_scene(model)
    pdec = model.head.onedecoder_head.plan_decoder
    if pdec.rescore_mode != "box" or not pdec.with_rescore or list(pdec.anchor_types) != [("temp", "2hz")]:
        raise RuntimeError(f"가정 위반: rescore_mode={pdec.rescore_mode} with_rescore={pdec.with_rescore} anchors={pdec.anchor_types}")
    cap = {}
    orig = pdec.rescore

    def wrapped(plan_cls, *args, **kw):
        cap["raw"] = plan_cls.detach().float().cpu().numpy().copy()
        r = orig(plan_cls, *args, **kw)
        cap["resc"] = r[0].detach().float().cpu().numpy().copy()
        return r
    pdec.rescore = wrapped
    dp = MMDataParallel(model.cuda(), device_ids=[0])
    from projects.mmdet3d_plugin.models.loader.navsim.dataset import plan_lidar_to_ego_poses  # noqa: E402
    rec = {k: [] for k in ("tokens", "frame_tokens", "cmd", "modes16", "poses16", "raw16", "resc16", "sel", "rescored")}
    t0 = time.time()
    with torch.no_grad():
        for i, data in enumerate(dl):
            cap.clear()
            res = dp(return_loss=False, rescale=True, **data)
            info = ds.data_infos[i]
            meta = data["img_metas"].data[0][0]
            if meta["token"] != info["token"]:
                raise RuntimeError(f"순서 불일치 {i}: {meta['token']} vs {info['token']}")
            if not info.get("is_eval_frame"):
                continue
            r = res[0]["img_bbox"] if "img_bbox" in res[0] else res[0]
            modes = np.asarray(r["plan_modes"], np.float32)
            selt = np.asarray(r["plan_temp_2hz"], np.float32)
            if "raw" in cap:
                raw, resc, did = cap["raw"][0], cap["resc"][0], True
            else:
                raise RuntimeError(f"{info['navsim_token']}: rescore 미호출(det/motion 출력 없음) — 배포 규칙과 다름")
            sel = int(np.argmax(resc))
            if modes.shape != (16, 8, 2) or not np.array_equal(modes[sel], selt):
                raise RuntimeError(f"{info['navsim_token']}: 선택 궤적이 plan_modes[argmax rescore] 와 다르다")
            rec["tokens"].append(info["navsim_token"]); rec["frame_tokens"].append(info["token"])
            rec["cmd"].append(int(np.argmax(info["driving_command"])))
            rec["modes16"].append(modes)
            rec["poses16"].append(np.stack([plan_lidar_to_ego_poses(m, info["lidar2ego"]) for m in modes]))
            rec["raw16"].append(raw); rec["resc16"].append(resc); rec["sel"].append(sel); rec["rescored"].append(did)
            if (i + 1) % 2000 == 0:
                print(f"[덤프] 프레임 {i + 1}/{len(ds)}, 평가 {len(rec['tokens'])} ({time.time() - t0:.0f}s)", flush=True)
    z = {k: np.asarray(v) for k, v in rec.items()}
    z["tokens"] = z["tokens"].astype("U64"); z["frame_tokens"] = z["frame_tokens"].astype("U64")
    np.savez(out / "modes.tmp.npz", **z)
    os.replace(out / "modes.tmp.npz", out / "modes.npz")
    man = dict(config=a.config, ckpt=osp.abspath(a.checkpoint), ann=osp.abspath(ann), selection=sel_info, n=len(z["tokens"]),
               frames=len(ds), seconds=time.time() - t0, cudnn_benchmark=False, daf_deterministic=True, seed=0,
               rescore_changed_frac=float((z["resc16"] < z["raw16"] - 1.0).any(-1).mean()),
               tool="tools/navsim/headroom/dump_eval_modes.py", finished=time.strftime("%F %T"))
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    (out / "DONE").write_text(time.strftime("%F %T"))
    print(f"[완료] {out}: {len(z['tokens'])} 장면, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    main()
