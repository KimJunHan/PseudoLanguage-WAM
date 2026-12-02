# 신규(2026-12-02): NAVSIM 교사 재선택 머리(docs/navsim_teacher_rerank_20261202.md §3) — tools/nusc_teacher_rerank/prep.py 의 NAVSIM 판.
#   수정(사본 차이): 입력 = 기존 NAVSIM 덤프(modes.npz·score/scores.npz), 라벨 = 후보별 PDM 하위 점수·EPDMS(EC 제외, /14).
"""(seed, split) 마다 머리 학습·판정용 배열 → results/navsim_teacher_rerank_20261202/prep_s{s}_{split}.npz
split: tune(chains_ext tune 36,205; 덤프 epdms90 tune_dirs ext) · held2(새 held 27,834; newheld.py) · navtest · navhard(evaldump, 라벨 없음).
학생 특징 X0 (n,16,43) = nuScenes v1 §7.0(b) 와 같은 종류: 궤적 16(모델 좌표 8 점 xy) · 모드 평균 대비 차 16 · cls 로짓(raw16, 재채점 전) · 순위 ·
  top1(raw argmax)과의 시점별 거리 8 · splat 점유 P(σ_v = 0, nuScenes 최종 값; 모델 plan_decoder.rescore_splat 그대로 호출).
splat·box 입력은 덤프의 예측 에이전트(상위 64, 상자 해독값 → 앵커 형식으로 되돌림, 운동 6 모드 sigmoid). 덤프 점수는 중심도가 곱해진 값이라
모델 내부(전 앵커, 중심도 없음)와 다를 수 있다 → 진단: 같은 입력으로 box 재채점을 다시 계산해 덤프 resc16 의 −999 표시와 token 단위 일치율을 기록(판정 무관).
계획 질의 feat16 (n,16,256), 교사 토큰 행 trow, 로그(log; 2 겹·섞기·부트스트랩 단위), 직전 행 prev(사슬, EC 용), 배포 선택 sel_dep = 덤프 sel(box 재채점 argmax),
라벨(tune·held2): epdms (n,16), sub (n,16,8), ncf (n,16) = 1[NC < 1].
사용: CUDA_VISIBLE_DEVICES="" python tools/navsim_teacher_rerank/prep.py --seed s --split tune|held2|navtest|navhard
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "epdms90"))
W = "results/navsim_teacher_rerank_20261202"
CONFIG = "configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py"
AGD = "results/navsim_epdms91_20261130/agentdump"
EVD = "results/navsim_epdms91_20261130/evaldump"
SPLIT_CODE = dict(tune=0, held2=1, navtest=2, navhard=3)


def load_split(seed, split):
    import switch_lib as SL
    import tune_switch as TS
    if split == "tune":
        d = SL.load_multi(TS.tune_dirs(seed, "ext"), os.path.join(TS.W, "chains_ext.npz"), "tune", os.path.join(TS.W, "ego_infos_ext.npz"))
        ag = [os.path.join(AGD, f"s{seed}_{x}", "modes.npz") for x in ("a", "b")]
    elif split == "held2":
        d = SL.load_multi([os.path.join(W, "held2", f"s{seed}")], os.path.join(W, "chains_held2.npz"), "held2", os.path.join(W, "ego_held2.npz"))
        ag = [os.path.join(W, "held2", f"s{seed}", "modes.npz")]
    else:
        dd = os.path.join(EVD, f"{split}_s{seed}")
        d = SL.C.load_modes_only(dd)
        d["log"] = None
        ag = [os.path.join(dd, "modes.npz")]
    keys = ("modes16", "raw16", "resc16", "ag_boxes", "ag_scores", "ag_trajs", "ag_traj_scores")
    tok, Z = [], {k: [] for k in keys}
    for f in ag:
        z = np.load(f)
        tok.append(z["tokens"].astype(str))
        for k in keys:
            Z[k].append(z[k])
    tok = np.concatenate(tok); ix = {t: i for i, t in enumerate(tok)}
    j = np.array([ix[t] for t in d["tokens"]])
    A = {k: np.concatenate(v)[j] for k, v in Z.items()}
    if not (np.array_equal(A["raw16"].astype(np.float64), d["raw"]) and np.array_equal(A["resc16"].astype(np.float64), d["resc"])):
        raise RuntimeError(f"s{seed} {split}: 에이전트 덤프 raw/resc 가 판정 자료와 다르다")
    return d, A


def splat_box(pd, A, sl):
    """→ P (b,16) splat 점유(σ_v 0), boxcol (b,16) box 재채점 충돌 표시(모델 rescore 와 같은 함수·같은 입력)."""
    import torch
    IW, IL, IH, SIN_YAW, COS_YAW = 3, 4, 5, 6, 7   # models/common/box3d.py 상수(여기서 import 하면 플러그인이 다른 이름으로 다시 등록됨)
    b = A["ag_boxes"][sl].astype(np.float32)                       # (b,64,10) 해독 [x,y,z,W,L,H,yaw,vx,vy,vz]
    sc = A["ag_scores"][sl].astype(np.float32)
    valid = sc > 0
    an = np.zeros(b.shape[:2] + (11,), np.float32)
    an[..., :3] = b[..., :3]
    dims = np.where(valid[..., None], np.maximum(b[..., 3:6], 1e-3), 1.0)
    an[..., [IW, IL, IH]] = np.log(dims)
    an[..., SIN_YAW] = np.sin(b[..., 6]); an[..., COS_YAW] = np.cos(b[..., 6])
    an[..., 8:11] = b[..., 7:10]
    tr = A["ag_trajs"][sl].astype(np.float32)                      # 절대 위치(상자 중심 + cumsum)
    mreg = tr - b[..., None, None, :2]                             # 누적 변위
    mcls = A["ag_traj_scores"][sl].astype(np.float32)
    mcls = np.where(valid[..., None], mcls, 1.0 / 6)
    t = lambda x: torch.as_tensor(x)
    plan_cls = t(A["raw16"][sl].astype(np.float32)); plan_reg = t(A["modes16"][sl].astype(np.float32))
    with torch.no_grad():
        rb, _ = pd.rescore(plan_cls.clone(), plan_reg, t(mcls), t(mreg), t(an), t(sc), ego_fut_mode=16)
        pd.rescore_splat(plan_cls.clone(), plan_reg, t(mcls), t(mreg), t(an), t(sc), sigma_v=0.0, penalty=1.0)
        P = pd._splat_last_P.numpy()
    boxcol = (rb.numpy() < plan_cls.numpy() - 500)
    return P.astype(np.float32), boxcol


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--split", required=True)
    ap.add_argument("--smoke", type=int, default=0, help="시험 전용: 앞 n token 만, 저장 경로 _smoke")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(8)
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    from tools.select_splat_rescore import _setup
    t0 = time.time()
    cfg = _setup(CONFIG)   # 플러그인 등록을 먼저(덤프 적재 모듈이 다른 이름으로 다시 import 해 중복 등록되는 것 방지)
    d, A = load_split(a.seed, a.split)
    n = len(d["tokens"]) if not a.smoke else a.smoke
    pdcfg = dict(cfg.model.head.onedecoder_head.plan_decoder)
    if pdcfg.get("rescore_mode", "box") != "box":
        raise SystemExit("NAVSIM 배포 rescore 가 box 가 아니다")
    pd = build_from_cfg(pdcfg, BBOX_CODERS)
    PS = np.zeros((n, 16), np.float32); BC = np.zeros((n, 16), bool)
    for s in range(0, n, 256):
        sl = slice(s, min(n, s + 256))
        PS[sl], BC[sl] = splat_box(pd, A, sl)
    if not np.isfinite(PS).all():
        raise RuntimeError("비유한 splat P")
    dump_col = (A["resc16"][:n] < A["raw16"][:n] - 500)
    agree = float((BC == dump_col).all(1).mean())
    sel_dep = d["sel"][:n]
    MODES = A["modes16"][:n].astype(np.float32); raw = d["raw"][:n].astype(np.float32)
    ar = np.arange(n); reg = MODES.reshape(n, 16, 16)
    rank = np.argsort(np.argsort(-raw, 1), 1); top = reg[ar, raw.argmax(1)]
    X0 = np.concatenate([reg, reg - reg.mean(1, keepdims=True), raw[..., None], rank[..., None],
                         np.linalg.norm((reg - top[:, None]).reshape(n, 16, 8, 2), axis=-1), PS[..., None]], -1).astype(np.float32)
    meta = np.load(os.path.join(W, "teacher", "meta.npz"))
    code = SPLIT_CODE[a.split]
    trow_map = {t: i for i, (t, sp) in enumerate(zip(meta["tokens"], meta["split"])) if sp == code}
    toks = d["tokens"][:n].astype(str)
    TROW = np.array([trow_map[t] for t in toks])
    out = dict(tokens=toks, trow=TROW, X0=X0, PS=PS, feat16=d["feat"][:n], sel_dep=sel_dep, raw=raw, veto=d["veto"][:n],
               box_reproduce_token_rate=agree)
    if a.split in ("tune", "held2"):
        out.update(log=d["log"][:n], prev=d["prev"][:n], epdms=d["epdms"][:n].astype(np.float32), sub=d["sub"][:n].astype(np.float32),
                   ncf=(d["sub"][:n, :, 0] < 1).astype(np.uint8))
        # epdms 열 정의 단언: Π(nc,dac,ddc,tlc) × (5 ep + 5 ttc + 2 lk + 2 hc)/14
        sb = d["sub"][:n]
        e = sb[..., :4].prod(-1) * (5 * sb[..., 4] + 5 * sb[..., 5] + 2 * sb[..., 6] + 2 * sb[..., 7]) / 14
        if np.abs(e - d["epdms"][:n]).max() > 1e-6:
            raise RuntimeError(f"epdms 열이 하위 점수 식과 다르다 {np.abs(e - d['epdms'][:n]).max()}")
    p = os.path.join(W, f"prep_s{a.seed}_{a.split}{'_smoke' if a.smoke else ''}.npz")
    np.savez(p, **out)
    print(f"[완료] s{a.seed} {a.split}: {n} token, box 재채점 재현(token 단위 16 모드 모두 일치) {agree:.4f}, P 평균 {PS.mean():.4f}, "
          f"{time.time() - t0:.0f}s → {p}", flush=True)


if __name__ == "__main__":
    main()
