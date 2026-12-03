# 수정(2026-12-03): 교사 mfhead — 새 파일. 동결된 v2 교사 캐시(18 층 영상 토큰, 4 키프레임)만으로 다중 프레임 3D 회귀 머리를 학습·추론.
"""규칙 = docs/teacher_mfhead_prereg_20261203.md(고정). 교사 순전파·LoRA 학습 없음.
  학습   python tools/teacher_mfhead/train_mfhead.py train --out results/teacher_mfhead_20261203/run [--max_iters N 스모크]
  추론   python tools/teacher_mfhead/train_mfhead.py infer --out <run> --split holdout|val
자료:
  영상 토큰  data/nuscenes/teacher_mfhead_vis/{vis_bf16.u16, index.json}  (extract_vis_mfhead.py)
  정답       data/vla_teacher/v4h/head_gt_{train,val}.pkl  (v4H build_head_gt_v4h.py 산출 — 같은 infos·같은 후보 규칙, 읽기만)
  과거 프레임 = 같은 scene_token 안 timestamp 순 앞 키프레임 1·2·3 개(없으면 마스크 — 장면 경계를 넘지 않는다)
  나누기     hold-out = fold_split.json holdout.A ∪ holdout.B (train 50 장면, 교사 쪽에서 이미 정해 둔 고정 집합) · 학습 = 나머지 train · val 은 1 회 추론"""
import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import head_mfhead as H  # noqa: E402

VIS = os.path.join(ROOT, "data/nuscenes/teacher_mfhead_vis")
GT_DIR = os.path.join(ROOT, "data/vla_teacher/v4h")
FOLD = os.path.join(ROOT, "data/vla_teacher/v2/fold_split.json")
HP = dict(epochs=24, batch=32, lr=2e-4, wd=0.01, warmup=500, clip=1.0, seed=0, eval_every=2, workers=16)   # 수정(2026-12-03): 배치 32 — step 이 CPU 커널 발사에 묶여(공유 CPU) 배치를 키워 상각


def quat_R(q):
    from pyquaternion import Quaternion
    return Quaternion(q).rotation_matrix


def l2g(info):
    Rl, tl = quat_R(info["lidar2ego_rotation"]), np.asarray(info["lidar2ego_translation"], float)
    Re, te = quat_R(info["ego2global_rotation"]), np.asarray(info["ego2global_translation"], float)
    return Re @ Rl, Re @ tl + te


def build_index(split):
    """split ∈ train|val → 표본 목록 [(token, [(token_k, R_rel, t_rel, dt) × 4 또는 None])] (infos 순서)."""
    infos = pickle.load(open(os.path.join(ROOT, f"data/infos/nuscenes_infos_{split}.pkl"), "rb"))["infos"]  # 프로젝트 생성 pkl
    by_scene = {}
    for i in infos:
        by_scene.setdefault(i["scene_token"], []).append(i)
    pose = {i["token"]: l2g(i) for i in infos}
    hist = {}
    for sc, L in by_scene.items():
        L.sort(key=lambda x: x["timestamp"])
        for n, i in enumerate(L):
            Rc, tc = pose[i["token"]]
            fr = []
            for k in range(H.N_FR):
                if n - k < 0:
                    fr.append(None); continue
                j = L[n - k]
                Rk, tk = pose[j["token"]]
                R_rel = Rc.T @ Rk; t_rel = Rc.T @ (tk - tc)
                fr.append((j["token"], R_rel, t_rel, (j["timestamp"] - i["timestamp"]) * 1e-6))
            hist[i["token"]] = fr
    return [(i["token"], i["scene_token"], hist[i["token"]]) for i in infos]


class DS:
    def __init__(self, items, gt):
        self.items, self.gt = items, gt
        idx = json.load(open(os.path.join(VIS, "index.json")))
        self.row = {t: r for r, t in enumerate(idx["tokens"])}
        self.shape = tuple(idx["shape"])
        self.mm = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import torch
        if self.mm is None:
            self.mm = np.memmap(os.path.join(VIS, "vis_bf16.u16"), dtype=np.uint16, mode="r", shape=self.shape)
        tok, _, fr = self.items[i]
        feats = np.zeros((H.N_FR, H.N_TOK, self.shape[2]), np.uint16)
        rays = np.zeros((H.N_FR, H.N_TOK, 6), np.float32); meta = np.zeros((H.N_FR, 5), np.float32); mask = np.zeros(H.N_FR, np.float32)
        for k, f in enumerate(fr):
            if f is None:
                continue
            tk, R_rel, t_rel, dt = f
            feats[k] = self.mm[self.row[tk]]
            rays[k] = H.cam_rays(self.gt_calib(tk), R_rel, t_rel)
            yaw = math.atan2(R_rel[1, 0], R_rel[0, 0])
            meta[k] = (dt, t_rel[0], t_rel[1], math.sin(yaw), math.cos(yaw)); mask[k] = 1.0
        g = self.gt[tok]
        if len(g["cls"]) > 300:
            raise ValueError(f"{tok}: GT {len(g['cls'])} > 쿼리 300")
        return dict(token=tok, feats=torch.from_numpy(feats.view(np.int16)), rays=torch.from_numpy(rays), meta=torch.from_numpy(meta),
                    mask=torch.from_numpy(mask), gt={k: v for k, v in g.items() if k not in ("calib", "scene")})

    def gt_calib(self, tk):
        return self.calib[tk]


def collate(items):
    import torch
    return dict(token=[x["token"] for x in items], feats=torch.stack([x["feats"] for x in items]), rays=torch.stack([x["rays"] for x in items]),
                meta=torch.stack([x["meta"] for x in items]), mask=torch.stack([x["mask"] for x in items]), gt=[x["gt"] for x in items])


def load_split():
    gt = {}
    for sp in ("train", "val"):
        gt.update(pickle.load(open(os.path.join(GT_DIR, f"head_gt_{sp}.pkl"), "rb")))   # 프로젝트 자체 생성(v4H 정답, 신뢰 경로)
    calib = {t: g["calib"] for t, g in gt.items()}
    tr = build_index("train"); va = build_index("val")
    f = json.load(open(FOLD))
    ho_sc = set(f["holdout"]["A"]["scenes"]) | set(f["holdout"]["B"]["scenes"])
    train = [x for x in tr if x[1] not in ho_sc]; hold = [x for x in tr if x[1] in ho_sc]
    return gt, calib, train, hold, va


def to_dev(b, dev):
    import torch
    feats = b["feats"].to(dev, non_blocking=True).view(torch.bfloat16).float()
    return feats, b["rays"].to(dev), b["meta"].to(dev), b["mask"].to(dev), [H.gt_to_device(g, dev) for g in b["gt"]]


def make_loader(ds, shuffle, seed=0, workers=16, batch=16):
    import torch
    g = torch.Generator(); g.manual_seed(seed)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, collate_fn=collate, pin_memory=True,
                                       drop_last=False, generator=g, persistent_workers=False, prefetch_factor=4)


def evaluate(head, loader, dev):
    import torch
    head.eval(); tot, n, parts = 0.0, 0, {}
    with torch.no_grad():
        for b in loader:
            feats, rays, meta, mask, gts = to_dev(b, dev)
            loss, p = H.set_loss(head(feats, rays, meta, mask), gts)
            tot += float(loss) * len(gts); n += len(gts)
            for k, v in p.items():
                parts[k] = parts.get(k, 0.0) + v * len(gts)
    head.train()
    return tot / n, {k: v / n for k, v in parts.items()}


def train(a):
    import torch
    torch.manual_seed(HP["seed"]); np.random.seed(HP["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False   # fp32 그대로(프로젝트 규칙)
    dev = "cuda"
    gt, calib, tr, ho, _ = load_split()
    print(f"학습 {len(tr)} · hold-out {len(ho)} 표본 · 과거 프레임 유효 비율 "
          f"{np.mean([[f is not None for f in x[2]] for x in tr], 0).round(3).tolist()}", flush=True)
    dtr, dho = DS(tr, gt), DS(ho, gt)
    dtr.calib = dho.calib = calib
    ltr = make_loader(dtr, True, HP["seed"], HP["workers"], HP["batch"])
    lho = make_loader(dho, False, 0, HP["workers"], HP["batch"])
    head = H.RegHead3D().to(dev)
    print(f"머리 파라미터 {sum(p.numel() for p in head.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    total = a.max_iters or HP["epochs"] * len(ltr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / HP["warmup"]) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(HP=HP, n_train=len(tr), n_hold=len(ho), total_iters=total), open(os.path.join(a.out, "config.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "train_log.jsonl"), "a")
    step, best, t0 = 0, float("inf"), time.time()
    for ep in range(HP["epochs"]):
        for b in ltr:
            feats, rays, meta, mask, gts = to_dev(b, dev)
            loss, parts = H.set_loss(head(feats, rays, meta, mask), gts)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"step {step}: 손실 비유한 {parts} — 원인 진단 필요")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(head.parameters(), HP["clip"])
            if not torch.isfinite(gn):
                raise FloatingPointError(f"step {step}: 기울기 노름 비유한 — 원인 진단 필요")
            opt.step(); sched.step(); step += 1
            if step % 50 == 0 or step <= 5:
                r = dict(step=step, ep=ep, loss=float(loss), gn=float(gn), lr=sched.get_last_lr()[0], s_per_it=(time.time() - t0) / step,
                         mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30, **parts)
                print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
            if a.max_iters and step >= a.max_iters:
                break
        if a.max_iters and step >= a.max_iters:
            hl, hp = evaluate(head, torch.utils.data.DataLoader(torch.utils.data.Subset(dho, range(64)), batch_size=16, collate_fn=collate,
                                                                 num_workers=4), dev)
            print(json.dumps(dict(smoke_holdout64=hl, **hp)), flush=True)
            torch.save(head.state_dict(), os.path.join(a.out, "smoke_head.pt"))
            return
        torch.save(dict(head=head.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), ep=ep, step=step), os.path.join(a.out, "last.pt"))
        if (ep + 1) % HP["eval_every"] == 0 or ep + 1 == HP["epochs"]:
            hl, hp = evaluate(head, lho, dev)
            r = dict(ep=ep + 1, step=step, holdout_loss=hl, **{f"ho_{k}": v for k, v in hp.items()}, elapsed_h=(time.time() - t0) / 3600)
            print(json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
            if hl < best:
                best = hl
                torch.save(head.state_dict(), os.path.join(a.out, "best_head.pt"))
                json.dump(r, open(os.path.join(a.out, "best.json"), "w"), indent=1)
    print("학습 끝", flush=True)


def infer(a):
    import torch
    dev = "cuda"
    gt, calib, _, ho, va = load_split()
    items = ho if a.split == "holdout" else va
    ds = DS(items, gt); ds.calib = calib
    head = H.RegHead3D().to(dev).eval()
    head.load_state_dict(torch.load(os.path.join(a.out, a.ckpt), map_location="cpu", weights_only=True))
    res = {}
    with torch.no_grad():
        for b in make_loader(ds, False, 0, HP["workers"], HP["batch"]):
            feats, rays, meta, mask, _ = to_dev(b, dev)
            outs = head(feats, rays, meta, mask)
            for j, t in enumerate(b["token"]):
                res[t] = H.decode(outs, j)
    pickle.dump(res, open(os.path.join(a.out, f"head_{a.split}.pkl"), "wb"))
    print(f"추론 끝 {a.split} {len(res)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "infer"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_iters", type=int, default=0, help="스모크 전용")
    ap.add_argument("--split", choices=["holdout", "val"], default="holdout")
    ap.add_argument("--ckpt", default="best_head.pt")
    a = ap.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or os.environ.get("HIPAD_ALLOW_GPU0") != "1":
        raise SystemExit("GPU0 전용: HIPAD_ALLOW_GPU0=1 CUDA_VISIBLE_DEVICES=0")
    (train if a.mode == "train" else infer)(a)


if __name__ == "__main__":
    main()
