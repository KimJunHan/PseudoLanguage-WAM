# 수정(2026-11-17): 안전 판정 채점기 오프라인 학습 — 신규 파일(기존 소스 무수정). docs/navsim_subscore_scorer_20261116.md §2.3 권장안.
"""모드별 NC/DAC/TTC 실패 헤드를 캐시 특징으로 학습한다(모델 전체 고정, 이미지 없음). CPU 기본(--device cpu), 고정 시드.
분할: 학습 창의 10 % = 보정 분할(token sha256 % 10 == 0, 사전 고정) — 온도 보정(헤드마다 T 하나, NLL 최소, 격자 탐색)에만 쓴다.
  나머지 90 % 로 고정 에폭 학습(조기 종료 없음 → 보정 분할이 선택에 쓰이지 않는다). 보류 5,000 창은 이 스크립트가 읽지 않는다.
손실: 헤드별 평범한 BCE(양성 가중 없음 — 확률이 그대로 의미를 가져야 사전 고정 문턱 0.5 가 뜻을 가진다. 설계 노트 §2.3 의 "역빈도 가중" 대신,
  온도 보정은 기울기만 바꾸고 치우침은 못 고치므로).
산출(--out): heads.pt(state_dict, 온도, 헤드 이름, 정규화, 시드, 입력 폴더), train_report.json(보정 분할 AUC·보정 전후 NLL·양성 비율).
사용: python tools/navsim/safety_scorer/train_heads.py --train <dir> [<dir> ...] --out <dir> [--epochs 20]
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

T_GRID = np.exp(np.linspace(np.log(0.25), np.log(8.0), 121))


def calib_mask(tokens):
    return np.array([int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little") % 10 == 0 for t in tokens])


def nll(z, y):
    z = np.asarray(z, np.float64)
    return float(np.mean(np.logaddexp(0, z) - y * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--heldout-tokens", default="results/navsim_headroom_20261116/tokens_5000.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--extra", action="store_true", help="수정(2026-11-17): heads_v3 (c) — 장면 상대 특징(common.extra_features) 입력 추가")
    ap.add_argument("--smoke-allow-overlap", action="store_true", help="코드 경로 스모크 전용(보류 token 과 겹쳐도 진행)")
    a = ap.parse_args()
    if a.threads > 12:
        raise SystemExit("CPU 스레드 ≤ 12")
    if a.device != "cpu" and (os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or os.environ.get("HIPAD_ALLOW_GPU0") != "1"):
        raise SystemExit("GPU 는 GPU0(HIPAD_ALLOW_GPU0=1)만")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.use_deterministic_algorithms(True)
    os.makedirs(a.out, exist_ok=True)
    d = C.concat([C.load_dir(p) for p in a.train])
    if a.heldout_tokens and os.path.exists(a.heldout_tokens):
        ho = set(np.load(a.heldout_tokens)["tokens"].astype(str))
        ov = ho & set(d["tokens"])
        if ov and not a.smoke_allow_overlap:
            raise SystemExit(f"학습 창이 보류 token {len(ov)} 개와 겹친다")
    if len(set(d["tokens"])) != len(d["tokens"]):
        raise SystemExit("학습 token 중복")
    y = C.labels(d)                                      # (n,16,H)
    cm = calib_mask(d["tokens"])
    tr = {k: v[~cm] for k, v in d.items()}
    ca = {k: v[cm] for k, v in d.items()}
    ytr, yca = y[~cm], y[cm]
    if cm.sum() < 100 and not a.smoke_allow_overlap:
        raise SystemExit(f"보정 분할 창 {cm.sum()} < 100 — 학습 창이 너무 적다")
    dev = torch.device(a.device)
    Q = torch.from_numpy(tr["feat"].reshape(-1, 256).astype(np.float32)).to(dev)
    TT = torch.from_numpy(tr["traj"].reshape(-1, 16)).to(dev)
    V = torch.from_numpy(tr["veto"].reshape(-1).astype(np.float32)).to(dev)
    Y = torch.from_numpy(ytr.reshape(-1, len(C.HEADS))).to(dev)
    NX = C.N_EXTRA if a.extra else 0
    X = torch.from_numpy(C.extra_features(tr).reshape(-1, C.N_EXTRA)).to(dev) if a.extra else None
    model = C.SafetyHeads(n_extra=NX).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    n = len(Q)
    steps = a.epochs * ((n + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    log = []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(n, generator=g).to(dev)
        tot = 0.0
        for i in range(0, n, a.batch):
            b = perm[i:i + a.batch]
            loss = Fn.binary_cross_entropy_with_logits(model(Q[b], TT[b], V[b], None if X is None else X[b]), Y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += float(loss) * len(b)
        log.append(dict(epoch=ep, train_bce=tot / n, sec=time.time() - t0))
        print(f"[학습] 에폭 {ep + 1}/{a.epochs} BCE {tot / n:.5f} ({time.time() - t0:.0f}s)", flush=True)
    model = model.cpu()
    zc = C.predict_logits(model, ca)                      # (nc,16,H)
    temps, rep = {}, {}
    for h, name in enumerate(C.HEADS):
        z, yy = zc[..., h].ravel(), yca[..., h].ravel()
        losses = [nll(z / T, yy) for T in T_GRID]
        T = float(T_GRID[int(np.argmin(losses))])
        temps[name] = T
        rep[name] = dict(calib_auc=C.auc(yy, z), calib_pos_rate=float(yy.mean()), train_pos_rate=float(ytr[..., h].mean()),
                         nll_before=nll(z, yy), nll_after=float(min(losses)), temperature=T,
                         calib_pred_fail_rate_at_0p5=float((1 / (1 + np.exp(-z / T)) >= 0.5).mean()))
    torch.save(dict(state_dict=model.state_dict(), temperatures=temps, heads=list(C.HEADS), norm_scale=C.NORM_SCALE.tolist(),
                    norm_offset=C.NORM_OFFSET.tolist(), seed=a.seed, n_extra=NX, train_dirs=[os.path.abspath(p) for p in a.train],
                    epochs=a.epochs, lr=a.lr, wd=a.wd, batch=a.batch), os.path.join(a.out, "heads.pt"))
    report = dict(n_train_windows=int((~cm).sum()), n_calib_windows=int(cm.sum()), heads=rep, epochs=log,
                  rule="보정 분할 = sha256(token) % 10 == 0; 고정 에폭; 평범한 BCE; 헤드별 온도(격자 0.25–8, NLL 최소)",
                  seconds=time.time() - t0)
    with open(os.path.join(a.out, "train_report.json"), "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
