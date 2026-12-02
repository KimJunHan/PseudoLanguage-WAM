# 신규(2026-12-02): 행동 토큰 주행 머리 v2 — NAVSIM 어댑터(CPU). 사전 등록 docs/action_head_v2_20261202.md, docs/navsim_action_head_20261202.md.
"""산출 W = results/navsim_action_head_20261202
  teacher_act.npz : navtrain(전수)·navtest·navhard token 의 교사 action 폴더 10 토큰(Intent 2 + Action 8) 은닉 1536 → PCA 256
                    (navtrain 2,000 token 무작위(시드 0)의 유효 토큰으로만 적합, 라벨 없음) + 교사 자신의 Action 줄 토큰(emitted, 없으면 −1).
  act_s{s}_{train,navtest,navhard}.npz : common/v2 스키마.
    좌표: 교사 프레임(+x 오른쪽, +y 전방) — 정답·복호 모두 이 프레임에서(교사 SFT 라벨과 같은 토큰화). EPDMS 제출 때 자차로(x_e = y_t, y_e = −x_t, heading = 누적 Δθ).
    X0 (n,16,46): 후보 xy(교사 프레임) 16 · 중심화 16 · raw 점수 · raw 순위 · top 후보와 단계별 거리 8 · resc 점수 · 앵커 3 [−resc, 순위, 모델 선택 sel 표시].
       veto16 은 쓰지 않는다(navtrain [5000,35000) 순위 token 은 안전 헤드 학습 표본이라 표본 안 값).
    scene = 로그 이름(2 겹 fold_of·S 섞기 단위), ev = 미래 8 포즈 완비, gt (n,8,2), gt_tok (n,8), rho (n,8,2), plan_anchor = 모델 선택 후보 xy.
단언: navtrain 정답 토큰 = 교사 GT jsonl 의 Action 줄(표본 2,000), 덤프 token 집합 = navtrain 후보 103,044 / navtest 12,146 / navhard 5,912.
사용: python tools/nusc_action_head/prep_navsim.py teacher | students
"""
import glob
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from common import SPECS, Codebook  # noqa: E402
import v2  # noqa: E402

W = os.path.join(ROOT, "results/navsim_action_head_20261202")
AD = os.path.join(ROOT, "results/navsim_epdms91_20261130/agentdump")
RD = os.path.join(W, "navtrain_dump")
ED = os.path.join(ROOT, "results/navsim_epdms91_20261130/evaldump")
CACHE = {"train": "data/navsim/laq_cache", "navtest": "data/navsim/laq_cache", "navhard": "data/navsim/laq_cache_navhard"}
INFOS = {"train": "data/infos/navsim_20261019/navsim_navtrain.pkl", "navtest": "data/infos/navsim_20261019/navsim_navtest.pkl",
         "navhard": "data/infos/navsim_navhard_20261105/navsim_navhard_two_stage.pkl"}
GTJ = "/home1/irteam/data-vol1/dl/navsim_v2/teacher/navsim_gt_v2sensor_cb_20261019/teacher_gt_navtrain.jsonl"
_ACT = re.compile(r"Action: ((?:<action_\d+>){8})")
SPEC = SPECS["navsim"]


def e2t(xy):
    xy = np.asarray(xy, np.float64); return np.stack([-xy[..., 1], xy[..., 0]], -1)


def t2e(xy):
    xy = np.asarray(xy, np.float64); return np.stack([xy[..., 1], -xy[..., 0]], -1)


def load_modes(paths):
    zs = [np.load(p) for p in paths]
    keys = ["tokens", "poses16", "raw16", "resc16", "sel", "feat16", "cmd"]
    return {k: np.concatenate([z[k] for z in zs]) for k in keys}


def student(split, s):
    if split == "train":
        ps = [f"{AD}/s{s}_a/modes.npz", f"{AD}/s{s}_b/modes.npz"] + [f"{RD}/s{s}_r{j}/modes.npz" for j in range(4)]
    else:
        ps = [f"{ED}/{split}_s{s}/modes.npz"]
    for p in ps:
        if not os.path.exists(p):
            raise SystemExit(f"덤프 없음 {p}")
    return load_modes(ps)


def all_tokens():
    """판정·학습에 쓰는 token 목록(시드 0 덤프 기준) — 교사 파일 행 순서."""
    out = {"train": np.concatenate([np.load(os.path.join(ROOT, "results/navsim_epdms90_20261123/chains_ext.npz"))["tokens"],
                                    np.load(os.path.join(RD, "chains_rest.npz"))["tokens"]]).astype(str)}   # 덤프 전 = 덤프 창 집합과 같은 목록
    for sp in ("navtest", "navhard"):
        out[sp] = np.load(f"{ED}/{sp}_s0/modes.npz")["tokens"].astype(str)
    return out


def _load_pt(arg):
    import torch
    torch.set_num_threads(1)
    p = arg
    x = torch.load(p, map_location="cpu", weights_only=True)
    return x["hidden"].float().numpy(), x["attn_mask"].numpy().astype(bool)


def cmd_teacher():
    from multiprocessing import get_context
    out = os.path.join(W, "teacher_act.npz")
    if os.path.exists(out):
        raise SystemExit("teacher_act.npz 있음")
    t0 = time.time(); toks = all_tokens()
    rows, src = [], []
    for sp in ("train", "navtest", "navhard"):
        for t in toks[sp]:
            rows.append(t); src.append(sp)
    rows = np.array(rows); src = np.array(src)
    if len(set(zip(rows, src))) != len(rows):
        raise RuntimeError("token 중복")
    paths = [os.path.join(ROOT, CACHE[s], "action", f"{t}.pt") for t, s in zip(rows, src)]
    miss = [p for p in paths if not os.path.exists(p)]
    if miss:
        raise RuntimeError(f"교사 action 캐시 없음 {len(miss)} 개 (예 {miss[:2]})")
    rng = np.random.default_rng(0); tr = np.where(src == "train")[0]; fit = rng.choice(tr, 2000, replace=False)
    with get_context("fork").Pool(16) as pool:
        F = pool.map(_load_pt, [paths[i] for i in fit], chunksize=16)
    X = np.concatenate([h[m] for h, m in F]).astype(np.float64)
    mu = X.mean(0); C = np.cov((X - mu).T); ev_, V = np.linalg.eigh(C); o = np.argsort(ev_)[::-1]
    Wp = V[:, o[:256]]; evr = float(ev_[o[:256]].sum() / ev_.sum())
    print(f"[PCA] 적합 토큰 {len(X)}, 설명 분산 {evr:.3f}, {time.time() - t0:.0f}s", flush=True)
    T = np.zeros((len(rows), SPEC["n_teacher"], 256), np.float16)
    with get_context("fork").Pool(16) as pool:
        for b in range(0, len(rows), 8000):
            R = pool.map(_load_pt, paths[b:b + 8000], chunksize=32)
            for k, (h, m) in enumerate(R):
                if h.shape[0] != SPEC["n_teacher"]:
                    raise RuntimeError(f"{paths[b + k]}: 토큰 수 {h.shape}")
                if not m.all():
                    raise RuntimeError(f"{paths[b + k]}: 마스크된 토큰 — 원인 확인 필요")
                T[b + k] = ((h - mu) @ Wp).astype(np.float16)
            print(f"  [교사] {min(b + 8000, len(rows))}/{len(rows)} {time.time() - t0:.0f}s", flush=True)
    if not np.isfinite(T.astype(np.float32)).all():
        raise RuntimeError("비유한 교사 토큰")
    em = {}
    for sp, d in (("train", "data/navsim/laq_cache/_index"), ("navhard", "data/navsim/laq_cache_navhard/_index")):
        for f in sorted(glob.glob(os.path.join(ROOT, d, "teacher_*.s*of2.jsonl"))):
            for ln in open(f):
                j = json.loads(ln); m = _ACT.search(j["gen_text"])
                key = (j["token"], "navhard" if sp == "navhard" else "nt")
                em[key] = [int(k) for k in re.findall(r"<action_(\d+)>", m.group(1))] if m else [-1] * 8
    E = np.array([em.get((t, "navhard" if s == "navhard" else "nt"), [-1] * 8) for t, s in zip(rows, src)], np.int64)
    if E.max() >= SPEC["K"]:
        raise RuntimeError("emitted 범위 밖")
    np.savez(out, tokens=rows, split=src, T=T, emitted=E, pca_mean=mu.astype(np.float32), pca_W=Wp.astype(np.float32), evr=evr)
    print(f"[교사] {len(rows)} 행, emitted 있음 {(E[:, 0] >= 0).mean():.3f}, {time.time() - t0:.0f}s", flush=True)


def gt_of(split, toks):
    import pickle  # 신뢰 자료: 저장소 자체 생성 NAVSIM infos
    sys.path.insert(0, os.path.join(ROOT, "tools/navsim/headroom")); sys.path.insert(0, os.path.join(ROOT, "tools/navsim/epdms92"))
    import dump_eval_features_agent as DF
    infos, _ = DF.PN.load_pkl(os.path.join(ROOT, INFOS[split]))
    by = {}
    for i in infos:
        by.setdefault(i["token"], i)
        if i.get("navsim_token"):
            by.setdefault(i["navsim_token"], i)
    n = len(toks); gt = np.zeros((n, 8, 2)); ev = np.zeros(n, bool); log = []
    for k, t in enumerate(toks):
        i = by[t]
        full = bool((np.asarray(i["gt_ego_fut_masks"]) == 1).all()) and len(i["gt_ego_fut_masks"]) >= 8
        ev[k] = full
        gt[k] = e2t(np.asarray(i["gt_ego_fut_trajs"], np.float64).cumsum(0)[:8, :2])
        log.append(i["log_name"])
    return gt, ev, np.array(log)


def x0_of(m):
    n = len(m["tokens"]); xy = e2t(m["poses16"][..., :2]).astype(np.float32)        # (n,16,8,2) 교사 프레임
    f = xy.reshape(n, 16, 16); raw = m["raw16"]; resc = m["resc16"]
    rank = np.argsort(np.argsort(-raw, 1), 1).astype(np.float32); top = xy[np.arange(n), raw.argmax(1)]
    dtop = np.linalg.norm(xy - top[:, None], axis=-1)
    arank = np.argsort(np.argsort(-resc, 1), 1).astype(np.float32); asel = (np.arange(16)[None] == m["sel"][:, None]).astype(np.float32)
    return np.concatenate([f, f - f.mean(1, keepdims=True), raw[..., None], rank[..., None], dtop, resc[..., None],
                           -resc[..., None], arank[..., None], asel[..., None]], -1).astype(np.float32), xy


def cmd_students():
    cb = Codebook(SPEC["codebook"], SPEC["K"])
    te = np.load(os.path.join(W, "teacher_act.npz"))
    trow = {(t, s): i for i, (t, s) in enumerate(zip(te["tokens"], te["split"]))}
    for sp in ("train", "navtest", "navhard"):
        gtc = None
        for s in range(3):
            out = os.path.join(W, f"act_s{s}_{sp}.npz")
            if os.path.exists(out):
                print(f"{out} 있음"); continue
            m = student(sp, s); toks = m["tokens"].astype(str)
            if gtc is None:
                gt, ev, logn = gt_of(sp, toks); gtok = np.full((len(toks), 8), -1, np.int64)
                for k in np.where(ev)[0]:
                    gtok[k] = cb.tokenize(gt[k])
                gtc = (toks, gt, ev, logn, gtok)
            if not np.array_equal(gtc[0], toks):
                raise RuntimeError(f"{sp} s{s}: 시드 간 token 순서 다름")
            _, gt, ev, logn, gtok = gtc
            X0, xy = x0_of(m)
            if not np.isfinite(X0).all():
                raise RuntimeError(f"{sp} s{s}: 비유한 X0")
            rho = np.zeros(gt.shape, np.float32); rho[ev] = v2.rho_target(cb.book, gtok[ev], gt[ev])
            np.savez(out, tokens=toks, scene=logn, ev=ev, feat=m["feat16"], X0=X0, gt=gt.astype(np.float32), gt_tok=gtok, rho=rho,
                     plan_dep=xy[np.arange(len(toks)), m["sel"]].astype(np.float32), plan_anchor=xy[np.arange(len(toks)), m["sel"]].astype(np.float32),
                     trow=np.array([trow[(t, sp)] for t in toks]), cmd=m["cmd"])
            print(f"[prep] {sp} s{s}: n {len(toks)} 평가 {int(ev.sum())}", flush=True)
    # 단언: navtrain 정답 토큰 = 교사 GT jsonl Action 줄(앞 2,000 개 일치 표본)
    z = np.load(os.path.join(W, "act_s0_train.npz")); pos = {t: i for i, t in enumerate(z["tokens"])}; chk = bad = 0
    for ln in open(GTJ):
        i = ln.find('"token": "'); t = ln[i + 10:i + 26]
        if t not in pos or not z["ev"][pos[t]]:
            continue
        j = json.loads(ln); a = _ACT.search(j["answer"])
        if a is None:
            continue
        ref = [int(k) for k in re.findall(r"<action_(\d+)>", a.group(1))]
        bad += int(ref != list(z["gt_tok"][pos[t]])); chk += 1
        if chk >= 2000:
            break
    print(f"[단언] 교사 GT Action 줄 대조 {chk} 개 중 불일치 {bad}", flush=True)
    if bad:
        raise RuntimeError("정답 토큰이 교사 SFT 라벨과 다르다 — 좌표·토큰화 확인")


if __name__ == "__main__":
    {"teacher": cmd_teacher, "students": cmd_students}[sys.argv[1]]()
