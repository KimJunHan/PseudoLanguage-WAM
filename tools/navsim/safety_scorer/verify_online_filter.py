# 수정(2026-11-17): 온라인 안전 필터(online_filter.py) 검증 — 신규 파일. 모델 소스 무수정.
"""dump_eval_split.py 와 같은 평가 경로(tools/test.py 와 같은 build·결정적 DAF·배치 1)로 navtest 앞 N 장면을 **온라인 필터를 켠 채** 추론하고,
평가 프레임마다 (1) 온라인 선택 색인 == 오프라인 apply_split 규칙(같은 헤드·규칙을 덤프 modes.npz 에 적용)의 선택 색인,
(2) 온라인 선택 궤적 → plan_lidar_to_ego_poses == 오프라인 필터 산출 navsim_pred.pkl 의 값(비트 단위),
(3) 온라인 기준 선택(필터 전 argmax) == 덤프 sel 을 단언하고, 위험값 차(온라인 GPU − 오프라인 CPU) 최대를 기록한다.
사용: HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 python tools/navsim/safety_scorer/verify_online_filter.py <config> <ckpt> \
  --heads <heads.pt> --rule-json <rule.json> --dump-dir <navtest dump> --filtered-pred <safetyfilter navsim_pred.pkl> --limit-scenes 300 --out <json>"""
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
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import ptq_fakequant as F  # noqa: E402
import ptq_navsim as PN  # noqa: E402
import common as C  # noqa: E402
import rules as RU  # noqa: E402
from online_filter import OnlineSafetyFilter  # noqa: E402

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmdet.apis import set_random_seed  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.datasets import build_dataloader as build_dataloader_origin  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("checkpoint")
    ap.add_argument("--heads", required=True); ap.add_argument("--rule-json", required=True)
    ap.add_argument("--dump-dir", required=True); ap.add_argument("--filtered-pred", required=True)
    ap.add_argument("--limit-scenes", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or os.environ.get("HIPAD_ALLOW_GPU0") != "1":
        raise SystemExit("GPU0 만(HIPAD_ALLOW_GPU0=1)")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요")
    if a.workers > 10:
        raise SystemExit("워커 ≤ 10")
    os.chdir(ROOT)
    if osp.exists(a.out):
        raise SystemExit(f"{a.out} 있음")
    # 오프라인 결정(apply_split.py 와 같은 계산)
    d = C.load_modes_only(a.dump_dir)
    ck = torch.load(a.heads, map_location="cpu", weights_only=True)
    hm = C.SafetyHeads(n_extra=int(ck.get("n_extra", 0))); hm.load_state_dict(ck["state_dict"])
    z = C.predict_logits(hm, d)
    T = np.array([ck["temperatures"][h] for h in C.HEADS])
    p = 1 / (1 + np.exp(-z / T))
    rj = json.load(open(a.rule_json))
    off_new = RU.apply(rj["rule"], rj["params"], p, d["resc"], d["veto"], d["sel"], d["L"])
    off_risk = RU.risk(p)
    idx = {t: i for i, t in enumerate(d["tokens"])}
    fpred = pickle.load(open(a.filtered_pred, "rb"))

    cfg = Config.fromfile(a.config)
    cfg.merge_from_dict({"cudnn_benchmark": False})
    F.import_plugin(cfg)
    torch.backends.cudnn.benchmark = False
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", None)
    set_random_seed(0, deterministic=False)
    if cfg.get("work_dir", None) is None:
        cfg.work_dir = osp.join("./work_dirs", osp.splitext(osp.basename(a.config))[0])
    cfg.data.test.work_dir = cfg.work_dir
    stem = osp.splitext(osp.abspath(a.out))[0]
    cfg.data.test.ann_file = PN.write_test_subset(cfg.data.test.ann_file, a.limit_scenes, stem + f"_first{a.limit_scenes}.pkl")
    ds = build_dataset(cfg.data.test)
    dl = build_dataloader_origin(ds, samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    model = F.build_model(cfg, a.checkpoint)
    model = model.cuda()
    flt = OnlineSafetyFilter(model, a.heads, a.rule_json)
    flt.install_eager()
    dp = MMDataParallel(model, device_ids=[0])
    from projects.mmdet3d_plugin.models.loader.navsim.dataset import plan_lidar_to_ego_poses  # noqa: E402
    n = n_over = n_idx_eq = n_bit = 0
    max_dr = 0.0
    mism = []
    t0 = time.time()
    with torch.no_grad():
        for i, data in enumerate(dl):
            flt.last = {}
            res = dp(return_loss=False, rescale=True, **data)
            info = ds.data_infos[i]
            if not info.get("is_eval_frame"):
                continue
            tok = info["navsim_token"]
            j = idx[tok]
            r = res[0]["img_bbox"] if "img_bbox" in res[0] else res[0]
            new = int(flt.last["new"][0]); sel = int(flt.last["sel"][0])
            if flt.last["layer"] != "head.onedecoder_head.plan_refine.5.plan_cls_branch":
                raise RuntimeError(f"{tok}: 마지막 plan_cls_branch = {flt.last['layer']}")
            if sel != int(d["sel"][j]):
                raise RuntimeError(f"{tok}: 필터 전 선택 {sel} ≠ 덤프 {d['sel'][j]}")
            max_dr = max(max_dr, float(np.abs(flt.last["risk"][0].cpu().numpy() - off_risk[j]).max()))
            plan = np.asarray(r[ds.plan_key], np.float32)
            mine = plan_lidar_to_ego_poses(plan, info["lidar2ego"])
            ok_idx = new == int(off_new[j]); ok_bit = np.array_equal(mine, np.asarray(fpred[tok]))
            n += 1; n_over += new != sel; n_idx_eq += ok_idx; n_bit += ok_bit
            if not (ok_idx and ok_bit):
                mism.append(dict(token=tok, online=new, offline=int(off_new[j]), sel=sel, bit=bool(ok_bit)))
    out = dict(n_eval_tokens=n, n_override_online=int(n_over), n_index_equal=int(n_idx_eq), n_bit_identical=int(n_bit),
               all_equal=(n_idx_eq == n and n_bit == n), max_abs_risk_diff_online_vs_offline=max_dr, mismatches=mism[:50],
               limit_scenes=a.limit_scenes, config=a.config, checkpoint=osp.abspath(a.checkpoint), heads=osp.abspath(a.heads),
               rule=rj["rule"], params=rj["params"], dump_dir=osp.abspath(a.dump_dir), filtered_pred=osp.abspath(a.filtered_pred),
               seconds=time.time() - t0, tool="tools/navsim/safety_scorer/verify_online_filter.py", finished=time.strftime("%F %T"))
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "mismatches"}, ensure_ascii=False, indent=1))
    if not out["all_equal"]:
        raise SystemExit("불일치 있음")


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    main()
