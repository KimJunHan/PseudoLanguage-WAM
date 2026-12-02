# 신규(2026-12-02): 행동 머리 B2D 어댑터 — dump_b2d.py 전수 기록(배포 GRPO full_s0 EMA) + 교사 캐시 action 폴더 → common.py 스키마(CPU).
"""산출 (W = results/b2d_action_head_20261202)
  teacher_act.npz : 교사 색인 49,929 키프레임(train 47,346 + val 2,583, 각자 out-of-fold 교사)의 action 폴더 8 토큰(Intent 2 + Action 6) PCA-256 사영
                    (PCA = train 표본 2,000 개(시드 0 무작위)의 토큰 16,000 개로만 적합, 라벨 없음 — tools/nusc_teacher_rerank/build_teacher_tokens.py 와 같은 식)
                    + emitted (N, 6) = 교사 생성 답(gen_text)의 Action 줄 토큰(-1 = <na> 또는 없음) + split(0 train / 1 val) + teacher(A/B).
  act_s0_{train,val}.npz : common.py 스키마 + B2D 추가 필드.
    tokens '<clip>/<frame:05d>' · scene = 경로 clip(2 겹 fold_of·S 군 섞기 단위) · ev = 2 Hz 미래 6 점 완비(gt_ego_fut_masks_2hz 모두 1)
    feat (n, M=48, 256) fp16 = 마지막 plan_refine 층 plan_cls_branch 입력(align_query, temp/spat 공유 계획 질의)
    X0 (n, 48, 33) = [temp_2hz 모드 궤적 12, 모드 평균을 뺀 궤적 12, cls 1, cls 순위 1, 최고 cls 모드 궤적과의 시점별 거리 6,
                     temp_2hz 박스 재채점 벌점 여부 1] — nuScenes X0(33-d) 와 같은 배치, 마지막 칸만 splat P 대신 B2D 배포 재채점의 박스 충돌 표시.
    gt (n, 6, 2) = gt_ego_fut_trajs_2hz 누적(평가기와 같은 값, 교사 좌표와 같음: 라이다 +x 오른쪽·+y 전방)
    gt_tok (n, 6) = 같은 코드북·같은 순차 토큰화(교사 SFT 라벨 targets.action_tokens 와 전수 일치 단언, -1 = 미래 불완전)
    plan_dep (n, 6, 2) = 배포 출력 plan_temp_2hz(개방 루프 지표 궤적) · sel_dep = 배포 모드(anchor_refer spat 2m cls argmax) · trow = teacher_act 행
    추가: reg (n, 4, 48, 6, 2) [temp_5hz, spat_2m, temp_2hz, spat_5m] · cls (n, 48) · plan_spat_2m · plan_temp_5hz (n, 6, 2) · coll_box (n, 48)
          ego_status (n, 6) · cmd (n,) · target (n, 2) · met_L2 (n, 3) · met_col (n, 3) (모델이 계산한 STP3 지표, 평가기 원값)
          충돌 재계산용(ST-P3, remap 전 원본): box_off (n+1,) · boxes (ΣA, 9) · attr (ΣA, 34)
단언(어긋나면 멈춤, 건너뛰지 않음): 기록 DONE·비스모크·val 비트 검사 = 전 프레임, 교사 키프레임 전부 기록됨, gt 가 교사 GT jsonl fut_traj 와 ≤ 1e-3 m,
  미래 완비 표시 일치, gt_tok = 교사 SFT 라벨 action_tokens(완비 표본 전부), 교사 캐시 모양 (8, 1536)·마스크 1·유한, emitted 범위 0..K-1,
  ST-P3 충돌 오프라인 재계산(배포 plan_temp_2hz) = 모델 기록 met_col (val 전수, train 표본 3,000).
시드: B2D 배포 GRPO 는 full_s0 하나뿐(results/b2d_grpo_20261112/runs/ 에 full_s0 만) → 학생 특징은 act_s0 하나. 3 시드 = 머리 초기화 시드 0/1/2(사전 등록 문서에 기록).
사용: python tools/nusc_action_head/prep_b2d.py [--workers 16] [--dump_dir D --out_dir D --allow_smoke (시험 전용)]
"""
import argparse
import glob
import json
import os
import re
import sys
import time
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
from common import SPECS, Codebook  # noqa: E402
import v2  # noqa: E402
from head_v2 import anchor_cols  # noqa: E402  (v2 앵커 3 열 — nuScenes·NAVSIM 과 같은 함수)

W = os.path.join(ROOT, "results/b2d_action_head_20261202")
CACHE = os.path.join(ROOT, "data/bench2drive/laq_cache")
IDX = os.path.join(CACHE, "_index")
TGT = "/home1/irteam/data-vol1/dl/b2d_v2/teacher/gt_v2_sensor_b2d/teacher_gt_b2d_{}.jsonl"
GROUPS = ["temp_5hz", "spat_2m", "temp_2hz", "spat_5m"]
NT, D = 8, 256
_ACT = re.compile(r"Action: ((?:<[a-z_0-9]+>){6})")


def parse_action(text, K):
    m = _ACT.search(text)
    if not m:
        return [-1] * 6
    t = re.findall(r"<([a-z_0-9]+)>", m.group(1))
    if t[0] == "na":
        return [-1] * 6
    v = [int(x[len("action_"):]) for x in t]
    if min(v) < 0 or max(v) >= K:
        raise RuntimeError(f"Action 토큰 범위 밖 {v}")
    return v


def load_act(tok):
    import torch
    x = torch.load(os.path.join(CACHE, "action", tok + ".pt"), map_location="cpu")
    h = x["hidden"].float().numpy(); m = x["attn_mask"].numpy()
    if h.shape != (NT, 1536) or m.shape != (NT,) or m.min() <= 0:
        raise RuntimeError(f"action/{tok}: 모양 {h.shape} 마스크 {m}")
    if not np.isfinite(h).all():
        raise RuntimeError(f"action/{tok}: 비유한")
    return h


def _job(tok):
    import torch
    torch.set_num_threads(1)
    return load_act(tok)


def teacher_file(out, K, workers):
    p = os.path.join(out, "teacher_act.npz")
    if os.path.exists(p):
        return p
    rows = []
    for f in sorted(glob.glob(os.path.join(IDX, "teacher_*.jsonl"))):
        for ln in open(f):
            d = json.loads(ln)
            rows.append((d["token"], d["part"].split(".")[0], d["teacher"], parse_action(d["gen_text"], K)))
    toks = [r[0] for r in rows]
    if len(set(toks)) != len(toks):
        raise RuntimeError("교사 색인 중복 token")
    split = np.array([0 if r[1] == "train" else 1 for r in rows], np.int8)
    tr = np.where(split == 0)[0]
    t0 = time.time()
    fit = np.sort(np.random.default_rng(0).choice(tr, 2000, replace=False))
    with get_context("fork").Pool(workers) as pool:
        X = np.concatenate(pool.map(_job, [toks[k] for k in fit], chunksize=8)).astype(np.float64)
        mu = X.mean(0); C = np.cov((X - mu).T)
        w, V = np.linalg.eigh(C); o = np.argsort(w)[::-1]
        Wm = V[:, o[:D]]; evr = float(w[o[:D]].sum() / w.sum())
        T = np.empty((len(toks), NT, D), np.float16)
        for b in range(0, len(toks), 4000):
            H = np.stack(pool.map(_job, toks[b:b + 4000], chunksize=16))
            v = (H - mu) @ Wm
            if np.abs(v).max() > 6e4:
                raise RuntimeError("fp16 범위 초과")
            T[b:b + 4000] = v.astype(np.float16)
            print(f"[교사] {b + len(H)}/{len(toks)} {time.time() - t0:.0f}s", flush=True)
    E = np.array([r[3] for r in rows], np.int64)
    np.savez(p, tokens=np.array(toks), T=T, emitted=E, split=split, teacher=np.array([r[2] for r in rows]),
             pca_mean=mu.astype(np.float32), pca_W=Wm.astype(np.float32), evr=evr, fit_idx=fit)
    print(f"[교사] {len(toks)} 키프레임 action 8 토큰 PCA256(설명 분산 {evr:.3f}), emitted 있음 {(E[:, 0] >= 0).mean():.3f} {time.time() - t0:.0f}s", flush=True)
    return p


def teacher_gt(split):
    """교사 SFT 라벨: token → (future_complete, fut_traj, action_tokens)"""
    out = {}
    for ln in open(TGT.format(split)):
        d = json.loads(ln); t = d["targets"]
        out[d["token"]] = (bool(t["future_complete"]), np.asarray(t["fut_traj"], np.float64), t.get("action_tokens"))
    return out


def stp3_col(trajs, gt, boxes, attr):
    """models/head/sparse_head.py compute_planner_metric_stp3 와 같은 계산(remap_box 포함, 같은 PlanningMetric).
    trajs (k, 6, 2) → (k, 6) 시점별 obj_box_col(정답 궤적도 충돌하는 시점 0). 평가기 plan_obj_box_col_{j}s = 앞 2j 시점 평균
    (evaluate_single_coll 은 시점별 독립 계산 — 자차 상자 회전 없음 — 이므로 6 시점 한 번 계산의 앞 2j 평균과 같다; prep 에서 모델 기록과 비트 대조)."""
    import importlib.util
    import torch
    # 평가기 파일을 그대로 적재(models 패키지 __init__ 의 상대 import 사슬을 피함 — 같은 소스 파일, 같은 PlanningMetric)
    sp = importlib.util.spec_from_file_location("b2d_metric_stp3", os.path.join(ROOT, "models/loader/evaluation/planning/metric_stp3.py"))
    mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
    pm = mod.PlanningMetric()
    b = torch.as_tensor(boxes).clone()
    tmp = b[:, 3].clone(); b[:, 3] = b[:, 4]; b[:, 4] = tmp; b[:, 6] = -b[:, 6] - np.pi / 2
    seg, ped = pm.get_label(b, torch.as_tensor(attr)[None])
    occ = torch.logical_or(seg, ped)
    g = torch.as_tensor(gt, dtype=torch.float32)[None]
    res = np.zeros((len(trajs), 6), np.float32)
    for k, tr in enumerate(trajs):
        _, bc = pm.evaluate_coll(torch.as_tensor(tr, dtype=torch.float32)[None], g, occ)
        res[k] = bc.numpy()
    return res


def horizon_col(c):
    """(…, 6) 시점별 → (…, 3) 평가기와 같은 float32 평균(앞 2j 시점)"""
    import torch
    t = torch.as_tensor(np.asarray(c, np.float32))
    return np.stack([t[..., :2 * j].mean(-1).numpy().astype(np.float64) for j in (1, 2, 3)], -1)


def _col_job(arg):
    import torch
    torch.set_num_threads(1)
    return stp3_col(*arg)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dump_dir", default=W); ap.add_argument("--out_dir", default=W); ap.add_argument("--allow_smoke", action="store_true")
    a = ap.parse_args()
    import torch
    os.makedirs(a.out_dir, exist_ok=True)
    spec = SPECS["b2d"]; cb = Codebook(spec["codebook"], spec["K"])
    t0 = time.time()
    tp = teacher_file(a.out_dir, cb.K, a.workers)
    tz = np.load(tp)
    trow_all = {t: i for i, t in enumerate(tz["tokens"])}
    for split in ("train", "val"):
        out = os.path.join(a.out_dir, f"act_s0_{split}.npz")
        if os.path.exists(out):
            print(f"{out} 이미 있음 → 재사용", flush=True); continue
        # 수정(2026-12-02 12:5x): train 은 키프레임 흐름 샤드 dump_train_k{0..n-1}(dump_b2d.py --kf_shard k/n), val 은 전 프레임 dump_val
        # 수정(2026-12-02 21시): glob 이 같은 이름의 로그 파일(dump_train_k0.log)까지 잡아 샤드 수를 6 으로 셌다 → 디렉터리만.
        dds = sorted(d for d in glob.glob(os.path.join(a.dump_dir, f"dump_{split}_k*")) if os.path.isdir(d)) or [os.path.join(a.dump_dir, f"dump_{split}")]
        S = []
        for dd in dds:
            meta = json.load(open(os.path.join(dd, "meta.json")))
            if not os.path.exists(os.path.join(dd, "DONE")) or ((meta["smoke"] or meta["start"] != 0) and not a.allow_smoke):
                raise SystemExit(f"{dd}: 미완성·스모크·부분 기록")
            if len(dds) > 1 and meta.get("kf_shard") != f"{dds.index(dd)}/{len(dds)}":
                raise SystemExit(f"{dd}: 샤드 표시 {meta.get('kf_shard')} 불일치")
            if split == "val" and not a.allow_smoke and (meta["n_bitexact_vs_results_pkl"] != meta["n_frames"] or meta["n_frames"] != 12806):
                raise SystemExit("val 비트 검사 표본 수가 전 프레임(12,806)과 다르다")
            for f in sorted(glob.glob(os.path.join(dd, "part_*.pt"))):
                S.extend(torch.load(f, map_location="cpu", weights_only=False))   # 신뢰 자료: 이 도구의 기록
        want = sorted(t for t, s in zip(tz["tokens"], tz["split"]) if s == (0 if split == "train" else 1))
        toks = [s["token"] for s in S]
        if len(set(toks)) != len(toks):
            raise RuntimeError("기록 중복 token")
        if not a.allow_smoke and sorted(toks) != want:
            raise RuntimeError(f"{split}: 기록 키프레임 {len(toks)} ≠ 교사 색인 {len(want)}")
        n = len(S)
        tg = teacher_gt(split)
        gt = np.stack([s["gt"] for s in S]).astype(np.float64).cumsum(1)          # gt_ego_fut_trajs_2hz 는 시점별 증분
        ev = np.array([bool((s["gt_mask"] == 1).all()) for s in S])
        gtok = np.full((n, 6), -1, np.int64); nbad = 0; dmax = 0.0
        for i, s in enumerate(S):
            fc, ft, at = tg[s["token"]]
            if fc != ev[i]:
                raise RuntimeError(f"{s['token']}: 미래 완비 표시 불일치(교사 {fc}, 기록 {ev[i]})")
            if ev[i]:
                dmax = max(dmax, float(np.abs(ft - gt[i]).max()))
                gtok[i] = cb.tokenize(gt[i])
                nbad += int(list(gtok[i]) != list(at))
        if dmax > 1e-3:
            raise RuntimeError(f"{split}: gt 가 교사 GT fut_traj 와 다름 {dmax}")
        if nbad:
            raise RuntimeError(f"{split}: gt_tok 가 교사 SFT 라벨과 {nbad} 표본에서 다름")
        M = S[0]["feat"].shape[0]
        reg = np.stack([np.stack([s["reg"][g] for g in GROUPS]) for s in S]).astype(np.float32)   # (n, 4, M, 6, 2)
        cls = np.stack([s["cls"] for s in S]).astype(np.float32)
        sel = np.array([s["sel"] for s in S], np.int64)
        cbx = np.stack([s["coll_box"] if s["coll_box"] is not None else np.zeros(M, bool) for s in S]).astype(np.float32)
        plan = np.stack([s["plan"]["plan_temp_2hz"] for s in S]).astype(np.float32)
        ar = np.arange(n)
        if not np.array_equal(plan, reg[ar, 2, sel]):
            raise RuntimeError("plan_temp_2hz ≠ reg[temp_2hz][sel]")
        r12 = reg[:, 2].reshape(n, M, 12)
        rank = np.argsort(np.argsort(-cls, 1), 1).astype(np.float32); top = reg[ar, 2, cls.argmax(1)]
        X0 = np.concatenate([r12, r12 - r12.mean(1, keepdims=True), cls[..., None], rank[..., None],
                             np.linalg.norm(reg[:, 2] - top[:, None], axis=-1), cbx[..., None]], -1).astype(np.float32)
        met_L2 = np.array([[s["metric"][f"plan_L2_{k}s"] for k in (1, 2, 3)] for s in S])
        met_col = np.array([[s["metric"][f"plan_obj_box_col_{k}s"] for k in (1, 2, 3)] for s in S])
        # 지표 재현: L2(평가기 compute_L2 = 앞 2k 점 평균 L2) · 충돌(ST-P3 오프라인 재계산)
        e = np.sqrt(((plan - gt) ** 2).sum(-1))
        l2r = np.stack([e[:, :2 * k].mean(1) for k in (1, 2, 3)], 1)
        dl2 = float(np.abs(l2r[ev] - met_L2[ev]).max()) if ev.any() else 0.0
        if dl2 > 1e-4:
            raise RuntimeError(f"{split}: L2 재계산이 모델 기록과 다름 {dl2}")
        off = np.concatenate([[0], np.cumsum([len(s["boxes"]) for s in S])]).astype(np.int64)
        boxes = np.concatenate([s["boxes"].numpy() for s in S]).astype(np.float32)
        attr = np.concatenate([s["attr"].numpy() for s in S]).astype(np.float32)
        chk = np.where(ev)[0]
        if split == "train" and len(chk) > 3000:
            chk = np.sort(np.random.default_rng(0).choice(chk, 3000, replace=False))
        with get_context("fork").Pool(a.workers) as pool:
            rc = horizon_col(np.stack(pool.map(_col_job, [(plan[i][None], gt[i], boxes[off[i]:off[i + 1]], attr[off[i]:off[i + 1]]) for i in chk], chunksize=16))[:, 0])
        if not np.allclose(rc, met_col[chk], rtol=0, atol=1e-7):
            raise RuntimeError(f"{split}: ST-P3 충돌 오프라인 재계산이 모델 기록과 다름({int((rc != met_col[chk]).any(1).sum())} 표본)")
        # v2(docs/action_head_v2_20261202.md §3): 앵커 = 배포 모델 자체 선택(anchor_refer cls argmax) → 점수 = −cls(작을수록 선택), [점수, 순위, 선택] 3 열
        anc = anchor_cols(-cls)
        if not np.array_equal(anc[ar, sel, 2], np.ones(n, np.float32)):
            raise RuntimeError("앵커 선택 표시 ≠ 배포 선택(동점?)")
        rho = np.zeros(gt.shape, np.float32)
        rho[ev] = v2.rho_target(cb.book, gtok[ev], gt[ev])
        np.savez(out, tokens=np.array(toks), scene=np.array([s["scene"] for s in S]), ev=ev,
                 feat=np.stack([s["feat"] for s in S]).astype(np.float16), X0=np.concatenate([X0, anc], -1).astype(np.float32), X0_v1_dim=X0.shape[-1],
                 rho=rho, plan_anchor=plan, gt=gt.astype(np.float32), gt_tok=gtok,
                 plan_dep=plan, trow=np.array([trow_all[t] for t in toks]), sel_dep=sel, reg=reg, cls=cls, coll_box=cbx,
                 plan_spat_2m=np.stack([s["plan"]["plan_spat_2m"] for s in S]).astype(np.float32),
                 plan_temp_5hz=np.stack([s["plan"]["plan_temp_5hz"] for s in S]).astype(np.float32),
                 ego_status=np.stack([s["ego_status"] for s in S]).astype(np.float32), cmd=np.array([s["cmd"] for s in S]),
                 target=np.stack([s["target"] for s in S]).astype(np.float32), met_L2=met_L2, met_col=met_col,
                 box_off=off, boxes=boxes, attr=attr, didx=np.array([s["idx"] for s in S]))
        gtl2 = np.sqrt(((cb.decode_batch(gtok[ev]) - gt[ev]) ** 2).sum(-1)).mean() if ev.any() else float("nan")
        print(f"[prep] {split}: n {n}, 평가(미래 완비) {int(ev.sum())}, M {M}, gt_tok = 교사 라벨 전수 일치, GT 대 교사 fut_traj 최대 차 {dmax:.1e}, "
              f"L2 재계산 최대 차 {dl2:.1e}, 충돌 재계산 일치 {len(chk)}, 정답 토큰 복호 ADE {gtl2:.4f} m, 배포 L2avg(재계산) "
              f"{l2r[ev].mean(0).mean():.4f}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
