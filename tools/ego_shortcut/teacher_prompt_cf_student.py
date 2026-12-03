# 수정(2026-12-03): NAVSIM·B2D 학생의 자차 속도 복사 비율 진단(새 파일, 학습·평가 코드 무변경).
#   두 경로를 따로 잰다.
#   (1) 교사 프롬프트 경로: 같은 표본을 교사 프롬프트 속도만 바꿔 다시 만든 캐시(teacher_prompt_cf_gen.py, 조건별 루트)로 학생을 돌린다.
#       학생 직접 자차 입력(E2 ego_input)은 실제값 그대로.
#   (2) 직접 입력 경로(참고): 원 학습 캐시 그대로, ego_input_encoder 입력의 속도만 바꾼다(b2d_cf.py 와 같은 훅).
#   표본마다 시간 뱅크를 reset() — 단일 프레임(폐쇄루프 시작 조건). 복사 비율 = 계획 끝점 거리의 (속도 × 계획 길이)에 대한 기울기.
# 사용:
#   pick: CUDA_VISIBLE_DEVICES="" python tools/ego_shortcut/teacher_prompt_cf_student.py pick --dataset navsim --out <picks.json>
#   run : CUDA_VISIBLE_DEVICES=3 python tools/ego_shortcut/teacher_prompt_cf_student.py run --dataset navsim --picks <picks.json> \
#           --cf_root <조건 루트들의 부모> --out <rows.jsonl>
import argparse
import copy
import glob
import json
import os
import sys

import numpy as np

DEF = dict(
    navsim=dict(config="configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py",
                ckpt="results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth",
                cache="data/navsim/laq_cache"),
    b2d=dict(config="configs/b2d/v2_teacher/stage2/test_e3_nuim.py",
             ckpt="results/b2d_grpo_20261112/runs/full_s0/final_ema.pth",
             cache="data/bench2drive/laq_cache"),
)
CONDS = ["true", "0", "1", "3", "6", "10", "unavailable"]


def build(cfg_path, cache_root=None):
    import importlib
    from mmcv import Config
    from mmdet.datasets import build_dataset
    cfg = Config.fromfile(cfg_path)
    importlib.import_module(".".join(os.path.dirname(cfg.plugin_dir).split("/")))
    cfg.data.test.test_mode = True
    if cache_root is not None:
        n = 0
        for p in cfg.data.test.pipeline:
            if p["type"].startswith("LoadTeacherCache"):
                p["cache_root"] = cache_root
                n += 1
        assert n == 1, "교사 캐시 적재기가 정확히 1 개여야 한다"
    return cfg, build_dataset(cfg.data.test)


def tok_of(ds, i):
    """수정(2026-12-03): NAVSIM info 는 'token', B2D 는 '<clip 폴더>/<frame_idx:05d>'(교사 캐시·ego_input 표 키)."""
    inf = ds.data_infos[i]
    if "token" in inf:
        return inf["token"]
    return f"{os.path.basename(str(inf['folder']).rstrip('/'))}/{int(inf['frame_idx']):05d}"


def v_of(ds, i):
    e = ds.ego_input
    return float(e[ds.data_infos[i]["token"]][0]) if isinstance(e, dict) else float(e[i][0])


def owner_index(cache):
    own = {}
    for f in glob.glob(f"{cache}/_index/teacher_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            own[r["token"]] = (r["teacher"], r["part"])
    return own


def cmd_pick(a):
    d = DEF[a.dataset]
    cfg, ds = build(d["config"])
    own = owner_index(d["cache"])
    infos = ds.data_infos
    cand = []
    for i in range(0, len(ds), a.stride):
        inf = infos[i]
        if a.dataset == "navsim" and not inf.get("is_eval_frame", True):
            continue
        o = own.get(tok_of(ds, i))
        if o is None or o[0] != "A" or not o[1].startswith("val."):
            continue
        cand.append(i)
    v = np.array([v_of(ds, i) for i in cand])
    rng = np.random.default_rng(0)
    cand = np.array(cand)
    pick = []
    for lo, hi in [(0, 1.0), (1.0, 5.0), (5.0, 60.0)]:
        c = cand[(v >= lo) & (v < hi)]
        pick += [int(x) for x in rng.choice(c, size=min(a.n_per_bin, len(c)), replace=False)]
    rows = [dict(idx=i, token=tok_of(ds, i), v_true=v_of(ds, i)) for i in pick]
    json.dump(rows, open(a.out, "w"), indent=0)
    with open(a.out.replace(".json", "_tokens.txt"), "w") as f:
        f.write("\n".join(r["token"] for r in rows) + "\n")
    print(f"[pick] {a.dataset} 후보 {len(cand)} → {len(rows)}", flush=True)


def cmd_run(a):
    import torch
    from mmcv.parallel import MMDataParallel, collate
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.models import build_detector
    d = DEF[a.dataset]
    picks = json.load(open(a.picks))
    cfg, _ = build(d["config"])
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    load_checkpoint(model, a.ckpt or d["ckpt"], map_location="cpu")
    model = MMDataParallel(model, device_ids=[0]).eval()
    decs = [m for m in model.modules() if hasattr(m, "ego_input_encoder")]
    banks = [m for n, m in model.named_modules() if hasattr(m, "reset") and "bank" in type(m).__name__.lower()]
    state = dict(v=None)
    if decs:
        dec = decs[0]
        sc0 = float(dec.ego_input_scale[0])

        def hook(mod, inp):
            if state["v"] is None:
                return None
            x = inp[0].clone()
            x[:, 0] = state["v"] / sc0
            return (x,)
        dec.ego_input_encoder.register_forward_pre_hook(hook)
    out = open(a.out, "w")
    # (조건 이름, 캐시 루트, 직접 입력 속도)
    jobs = [("cache", d["cache"], None)]
    jobs += [(f"prompt={c}", os.path.join(a.cf_root, f"v_{c}"), None) for c in CONDS
             if os.path.isdir(os.path.join(a.cf_root, f"v_{c}"))]
    if decs:
        jobs += [(f"direct={s:g}", d["cache"], float(s)) for s in (0, 1, 3, 6, 10)]
    for name, root, vin in jobs:
        _, ds = build(d["config"], root)
        state["v"] = vin
        for n, p in enumerate(picks):
            assert tok_of(ds, p["idx"]) == p["token"]
            data = collate([ds[p["idx"]]], samples_per_gpu=1)
            for b in banks:
                b.reset()
            with torch.no_grad():
                res = model(return_loss=False, rescale=True, **data)
            bb = res[0]["img_bbox"] if "img_bbox" in res[0] else res[0]
            row = dict(cond=name, n=n, idx=p["idx"], token=p["token"], v_true=p["v_true"])
            for k, v in bb.items():
                if k.startswith("plan") and hasattr(v, "cpu"):
                    row[k] = np.asarray(v.cpu().float().numpy()).round(3).tolist()
            out.write(json.dumps(row) + "\n")
            out.flush()
        print(f"[run] {name} 완료 ({len(picks)} 표본)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick", "run"])
    ap.add_argument("--dataset", choices=["navsim", "b2d"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--picks")
    ap.add_argument("--cf_root")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--n_per_bin", type=int, default=16)
    ap.add_argument("--stride", type=int, default=7)
    a = ap.parse_args()
    (cmd_pick if a.cmd == "pick" else cmd_run)(a)


if __name__ == "__main__":
    main()
