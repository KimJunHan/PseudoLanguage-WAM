# 신규(2026-12-02): GT 토큰 복호 궤적의 충돌 바닥(≈0.14 %) 원인 진단. CPU 전용, 판정 결과·기존 파일은 건드리지 않는다.
"""val 평가 표본을 읽지만 모델 선택이 아닌 '코드북 복호·평가기' 진단이다(튜닝·선택에 쓰지 않음).

  평가기 = tools/eval_nusc_planning.py single_coll(공식 SparseDrive 식): 자차 yaw = get_yaw(traj)
    - ||traj[-1]-traj[0]|| < 0.5 m 이면 전 시점 yaw = π/2(전방 +y)
    - 아니면 yaw_t = atan2(p_{t+1}-p_{t-1}) (p_{-1}=원점), 마지막은 atan2(p_5-p_4)
  이 파일의 single_coll_yaw 는 yaw 를 명시 입력으로 받는 같은 식(get_yaw 를 주면 single_coll 과 비트 단위 동일임을 검증).

  반사실: base(복호 위치+복호 접선 yaw) · a(GT 위치+복호 yaw) · b(복호 위치+GT yaw) · c(복호 위치+코드북 Δθ 누적 yaw, 평가기 변경)
         · d(배포 계획 plan_dep 의 같은 분해).
  선택지(재시도용, 사전 등록 뒤에만 사용): decode_with_heading(Δθ 누적 heading 반환), decode_forward_stop(평가기 그대로, 권장) · decode_snap_static(기각 가설 대조).
사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/nusc_action_head/coll_floor_analysis.py
"""
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from tools.nusc_action_head.common import SPECS, Codebook, cum_avg  # noqa: E402

W = os.path.join(ROOT, "results/nusc_action_head_20261202")
OUT = os.path.join(W, "coll_floor")
HZ = SPECS["nusc"]["horizons"]


# ------------------------------------------------------------------ 평가기 변형(yaw 명시 입력)
def get_yaw_np(traj):
    import torch
    from tools.eval_nusc_planning import get_yaw
    return get_yaw(torch.as_tensor(traj, dtype=torch.float32)).numpy()


def single_coll_yaw(traj, fut, yaw):
    """single_coll 과 같은 식, yaw (6,) 를 명시 입력."""
    import torch
    from tools.eval_nusc_planning import check_collision
    traj = torch.as_tensor(traj, dtype=torch.float32)
    n = traj.shape[0]
    ego = traj.new_zeros((n, 7)); ego[:, :2] = traj
    ego[:, 3:6] = ego.new_tensor([4.084, 1.85, 1.56]); ego[:, 6] = torch.as_tensor(yaw, dtype=torch.float32)
    return np.array([bool(check_collision(ego[t], torch.as_tensor(fut[t], dtype=torch.float32))) for t in range(n)])


def ego_poly(p, yaw):
    from shapely.geometry import Polygon
    from tools.eval_nusc_planning import box3d_to_corners
    import torch
    # check_collision 은 float32 텐서에서 오프셋을 더한다 — 같은 정밀도로 재현
    e0 = torch.tensor([p[0], p[1], 0, 4.084, 1.85, 1.56, yaw], dtype=torch.float32)
    e0[0] += 0.5 * torch.cos(e0[6]); e0[1] += 0.5 * torch.sin(e0[6])
    c = box3d_to_corners(e0.unsqueeze(0))[0, [0, 3, 7, 4], :2]
    return Polygon([(q[0], q[1]) for q in c])


def box_polys(boxes):
    from shapely.geometry import Polygon
    from tools.eval_nusc_planning import box3d_to_corners
    if len(boxes) == 0:
        return []
    cs = box3d_to_corners(np.asarray(boxes, np.float32))[:, [0, 3, 7, 4], :2]
    return [Polygon([(q[0], q[1]) for q in c]) for c in cs]


# ------------------------------------------------------------------ 재시도용 선택지(판정에 쓰지 않음)
def decode_with_heading(cb, toks):
    """toks (n,T) → (pos (n,T,2), heading (n,T)) heading = π/2 + 누적 Δθ(평가기 좌표: 전방 +y).
    주의: 이 heading 을 충돌에 쓰려면 평가기(get_yaw)를 바꿔야 한다 → 문헌 수치와 비교 불가."""
    toks = np.asarray(toks); n, T = toks.shape
    pos = np.zeros((n, 2)); th = np.zeros(n); P = np.zeros((n, T, 2)); H = np.zeros((n, T))
    for t in range(T):
        b = cb.book[toks[:, t]]
        c, s = np.cos(th), np.sin(th)
        pos = pos + np.stack([c * b[:, 0] - s * b[:, 1], s * b[:, 0] + c * b[:, 1]], -1)
        th = th + b[:, 2]
        P[:, t] = pos; H[:, t] = np.pi / 2 + th
    return P, H


def decode_forward_stop(cb, toks, eps=0.01):
    """평가기를 그대로 두는 복호 후처리(권장 선택지): 변위 |Δxy| < eps 인 '정지' 토큰(예: #13 = (0.23, -0.14) mm, 방향 -31.2°)의
    국소 변위를 같은 크기의 국소 전방 (0, |Δxy|) 으로 돌린다. 위치 변화 ≤ |Δxy|(#13 은 0.27 mm), Δθ 는 그대로.
    → 정지 구간 접선 yaw = 누적 heading(π/2+θ) 이 되어 공식 get_yaw 가 코드북 잔차 방향 대신 진행 방향을 본다."""
    book = cb.book.copy()
    n = np.linalg.norm(book[:, :2], axis=1); m = n < eps
    book[m, 0] = 0.0; book[m, 1] = n[m]
    toks = np.asarray(toks); N, T = toks.shape
    pos = np.zeros((N, 2)); th = np.zeros(N); out = np.zeros((N, T, 2))
    for t in range(T):
        b = book[toks[:, t]]
        c, s = np.cos(th), np.sin(th)
        pos = pos + np.stack([c * b[:, 0] - s * b[:, 1], s * b[:, 0] + c * b[:, 1]], -1)
        th = th + b[:, 2]
        out[:, t] = pos
    return out


def decode_snap_static(cb, toks, thr=0.5, margin=0.05):
    """평가기를 그대로 두는 위치 후처리: 복호 궤적의 총 이동 ||p5-p0|| 가 정지 분기 문턱(0.5 m) 근처
    (thr ± margin) 이면서 문턱을 넘으면, 정지 분기(yaw=π/2)로 들어가도록 p0 기준 축소. 정지 궤적의 접선 yaw 잡음 차단.
    (진단 결과 원인이 정지 분기 경계일 때만 의미가 있다 — 보고 참조)"""
    P = cb.decode_batch(toks).copy()
    d = np.linalg.norm(P[:, -1] - P[:, 0], axis=-1)
    m = (d >= thr) & (d < thr + margin)
    if m.any():
        s = (thr - 1e-3) / d[m]
        P[m] = P[m, :1] + (P[m] - P[m, :1]) * s[:, None, None]
    return P


# ------------------------------------------------------------------ 표본별 작업
def _job(arg):
    import torch
    torch.set_num_threads(1)
    from tools.eval_nusc_planning import single_coll
    gt, dec, hd, plan, fut = arg
    yg, yd, yp = get_yaw_np(gt), get_yaw_np(dec), get_yaw_np(plan)
    gc = single_coll(torch.as_tensor(gt).float().clone(), fut).numpy()
    base_ref = single_coll(torch.as_tensor(dec).float().clone(), fut).numpy()
    r = dict(
        gc=gc, base_ref=base_ref,
        base=single_coll_yaw(dec, fut, yd),
        a=single_coll_yaw(gt, fut, yd), b=single_coll_yaw(dec, fut, yg), c=single_coll_yaw(dec, fut, hd),
        gt_c=single_coll_yaw(gt, fut, hd),               # GT 위치 + Δθ heading(참고)
        p_base=single_coll(torch.as_tensor(plan).float().clone(), fut).numpy(),
        p_a=single_coll_yaw(gt, fut, yp), p_b=single_coll_yaw(plan, fut, yg),
        yg=yg, yd=yd, yp=yp)
    det = []
    for t in np.where(r["base"] & ~gc)[0]:
        pe = ego_poly(dec[t], yd[t]); pg = ego_poly(gt[t], yg[t])
        bp = box_polys(fut[t]); hit = [k for k, q in enumerate(bp) if pe.intersects(q)]
        k = hit[0]
        det.append(dict(t=int(t), pos_err=float(np.linalg.norm(dec[t] - gt[t])),
                        dyaw_deg=float(np.degrees(np.angle(np.exp(1j * (yd[t] - yg[t]))))),
                        yaw_gt_deg=float(np.degrees(yg[t])), yaw_dec_deg=float(np.degrees(yd[t])),
                        n_hit=len(hit), overlap_area=float(pe.intersection(bp[k]).area),
                        gt_dist_to_box=float(pg.distance(bp[k])), gt_dist_min_all=float(min(pg.distance(q) for q in bp)),
                        disp_gt=float(np.linalg.norm(gt[-1] - gt[0])), disp_dec=float(np.linalg.norm(dec[-1] - dec[0])),
                        speed_gt_t=float(np.linalg.norm(gt[min(t + 1, 5)] - (gt[t - 1] if t > 0 else np.zeros(2))) / (1.0 if 0 < t < 5 else 0.5)),
                        a=bool(r["a"][t] & ~gc[t]), b=bool(r["b"][t] & ~gc[t]), c=bool(r["c"][t] & ~gc[t]),
                        box=[float(v) for v in fut[t][k]]))
    pdet = []
    for t in np.where(r["p_base"] & ~gc)[0]:
        pdet.append(dict(t=int(t), a=bool(r["p_a"][t]), b=bool(r["p_b"][t]),
                         pos_err=float(np.linalg.norm(plan[t] - gt[t])),
                         dyaw_deg=float(np.degrees(np.angle(np.exp(1j * (yp[t] - yg[t])))))))
    r["det"] = det; r["pdet"] = pdet
    return r


def _snap_job(arg):
    import torch
    torch.set_num_threads(1)
    from tools.eval_nusc_planning import single_coll
    gt, a, b, fut = arg
    gc = single_coll(torch.as_tensor(gt).float().clone(), fut)
    return [(single_coll(torch.as_tensor(x).float().clone(), fut) & ~gc).numpy() for x in (a, b)]


def rate(M):
    """M (n,6) bool → judge 와 같은 평균 [1s,2s,3s,avg] (%)"""
    return [round(100 * v, 4) for v in cum_avg(M.astype(np.float64).mean(0), HZ)]


def main():
    import torch
    os.makedirs(OUT, exist_ok=True)
    z = np.load(os.path.join(W, "act_s0_val.npz"))
    ev = z["ev"]; toks = z["tokens"][ev]; gt = z["gt"][ev].astype(np.float64); gtok = z["gt_tok"][ev]
    plan = z["plan_dep"][ev].astype(np.float64)
    cb = Codebook(SPECS["nusc"]["codebook"], SPECS["nusc"]["K"])
    dec = cb.decode_batch(gtok)
    P2, H = decode_with_heading(cb, gtok)
    assert np.allclose(P2, dec)
    d = torch.load(os.path.join(ROOT, "results/nusc_teacher_rerank_20261201/dump_s0_val/dump.pt"), map_location="cpu", weights_only=False)
    fut = {s["token"]: s["fut"] for s in d["samples"]}
    jobs = [(gt[i], dec[i], H[i], plan[i], fut[t]) for i, t in enumerate(toks)]
    with get_context("fork").Pool(16) as pool:
        R = pool.map(_job, jobs, chunksize=16)
    S = lambda k: np.stack([r[k] for r in R])
    gc = S("gc")
    base, base_ref = S("base") & ~gc, S("base_ref") & ~gc
    # 검증: 명시 yaw 변형 = single_coll
    assert np.array_equal(base, base_ref), "single_coll_yaw(get_yaw) != single_coll"
    ex = lambda k: S(k) & ~gc
    res = dict(note="val 진단(코드북 복호·평가기 특성) — 모델 선택·튜닝에 쓰지 않음. 같은 평균 = 시점별 평균 → h(2,4,6) 누적 평균 → 평균.",
               n_eval=int(ev.sum()), variant_matches_single_coll=True,
               GT_self_col=rate(gc),
               rates={"base(GTtok, judge 재현)": rate(base), "a: GT위치+복호yaw": rate(ex("a")),
                      "b: 복호위치+GTyaw": rate(ex("b")), "c: 복호위치+Δθ heading(평가기 변경)": rate(ex("c")),
                      "ref: GT위치+Δθ heading(평가기 변경)": rate(ex("gt_c")),
                      "plan_dep base": rate(ex("p_base")), "plan_dep a: GT위치+plan yaw": rate(ex("p_a")),
                      "plan_dep b: plan위치+GT yaw": rate(ex("p_b"))})
    # snap 선택지 효과(평가기 그대로)
    dec_s = decode_snap_static(cb, gtok)
    nchg = int((np.abs(dec_s - dec).sum((1, 2)) > 0).sum())
    # head.nusc_collisions/_coll_job 과 같은 식(single_coll, GT 충돌 시점 제외) — head.py 는 sys.path 의 'common' 충돌로 import 하지 않음
    with get_context("fork").Pool(16) as pool:
        Rs = pool.map(_snap_job, [(gt[i], dec_s[i], dec[i], fut[t]) for i, t in enumerate(toks)], chunksize=16)
    cs = {"snap": np.stack([r[0] for r in Rs]), "base": np.stack([r[1] for r in Rs])}
    dec_f = decode_forward_stop(cb, gtok)
    with get_context("fork").Pool(16) as pool:
        Rf = pool.map(_snap_job, [(gt[i], dec_f[i], plan[i], fut[t]) for i, t in enumerate(toks)], chunksize=16)
    res["option_forward_stop(권장, 평가기 그대로)"] = dict(
        eps=0.01, n_stop_tokens_in_book=int((np.linalg.norm(cb.book[:, :2], axis=1) < 0.01).sum()),
        GTtok_col=rate(np.stack([r[0] for r in Rf])), plan_dep_col_check=rate(np.stack([r[1] for r in Rf])),
        max_pos_change=float(np.abs(dec_f - dec).max()),
        L2_ADE=float(np.linalg.norm(dec_f - gt, axis=-1).mean()))
    res["option_snap_static(기각된 가설: 정지 분기 경계)"] = dict(n_changed=nchg, base=rate(cs["base"].astype(bool)), snap=rate(cs["snap"].astype(bool)),
                                     L2_ADE_base=float(np.linalg.norm(dec - gt, axis=-1).mean()),
                                     L2_ADE_snap=float(np.linalg.norm(dec_s - gt, axis=-1).mean()))
    # 사례 분류
    cases = []
    for i, r in enumerate(R):
        for c in r["det"]:
            c["token"] = str(toks[i]); c["i"] = i
            stat_flip = (c["disp_gt"] < 0.5) != (c["disp_dec"] < 0.5)
            c["static_branch_flip"] = bool(stat_flip)
            if c["gt_dist_to_box"] < 0.05:
                cat = "box_placement(GT 스침 <5cm)"
            elif c["a"] and not c["b"]:
                cat = "yaw_heading"
            elif c["b"] and not c["a"]:
                cat = "quant_position"
            elif c["a"] and c["b"]:
                cat = "both(yaw·위치 각각 단독 충분)"
            else:
                cat = "joint(위치+yaw 동시 필요)"
            c["cat"] = cat
            cases.append(c)
    cat_cnt = {}
    for c in cases:
        cat_cnt[c["cat"]] = cat_cnt.get(c["cat"], 0) + 1
    arr = lambda k: np.array([c[k] for c in cases])
    res["n_cases"] = len(cases); res["n_samples"] = len({c["i"] for c in cases})
    res["cases_by_t"] = np.bincount(arr("t"), minlength=6).tolist()
    res["categories"] = cat_cnt
    res["static_branch_flip"] = int(arr("static_branch_flip").sum())
    res["case_stats"] = {k: dict(median=float(np.median(arr(k))), p90=float(np.percentile(arr(k), 90)), max=float(np.max(np.abs(arr(k)))))
                         for k in ("pos_err", "dyaw_deg", "overlap_area", "gt_dist_to_box", "disp_gt", "disp_dec", "speed_gt_t")}
    res["abs_dyaw_ge_5deg"] = int((np.abs(arr("dyaw_deg")) >= 5).sum())
    res["low_speed_lt_1mps"] = int((arr("speed_gt_t") < 1.0).sum())
    pc = [p for r in R for p in r["pdet"]]
    res["plan_dep_cases"] = dict(n=len(pc), yaw_only=sum(p["a"] and not p["b"] for p in pc),
                                 pos_only=sum(p["b"] and not p["a"] for p in pc), both=sum(p["a"] and p["b"] for p in pc),
                                 joint=sum(not p["a"] and not p["b"] for p in pc))
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, ensure_ascii=False)
    json.dump(cases, open(os.path.join(OUT, "cases.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))



# ================================================================== 표현 후보별 바닥(GT 토큰, 모델 없음) — floor_options.json
def decode_with_book(book, toks):
    toks = np.asarray(toks); N, T = toks.shape
    pos = np.zeros((N, 2)); th = np.zeros(N); out = np.zeros((N, T, 2))
    for t in range(T):
        b = book[toks[:, t]]
        c, s = np.cos(th), np.sin(th)
        pos = pos + np.stack([c * b[:, 0] - s * b[:, 1], s * b[:, 0] + c * b[:, 1]], -1)
        th = th + b[:, 2]
        out[:, t] = pos
    return out


def forward_stop_book(cb, eps=0.01):
    """정지 토큰(|Δxy|<eps)의 국소 변위를 국소 전방으로 돌린 코드북 사본(decode_forward_stop 과 같은 규칙)."""
    book = cb.book.copy(); n = np.linalg.norm(book[:, :2], axis=1); m = n < eps
    book[m, 0] = 0.0; book[m, 1] = n[m]
    return book


def tokenize_beam(cb, gts, B=8, C=32, chunk=1024):
    """같은 코드북·같은 순차 자세 누적에서 전체 지평 Σ|p_t − gt_t|² 를 최소화하는 빔 탐색(폭 B, 단계별 후보 C).
    greedy(Codebook.tokenize) 는 B=1·C=1 에 해당. gts (n,T,2) → (n,T) int."""
    book = cb.book; bxy = book[:, :2]; N, T, _ = gts.shape; out = np.zeros((N, T), np.int64)
    for a in range(0, N, chunk):
        g = gts[a:a + chunk]; n = len(g)
        pos = np.zeros((n, 1, 2)); th = np.zeros((n, 1)); cost = np.zeros((n, 1)); hist = np.zeros((n, 1, 0), np.int64)
        for t in range(T):
            c, s = np.cos(-th), np.sin(-th)                                 # (n,b)
            d = g[:, None, t] - pos
            tgt = np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1]], -1)   # (n,b,2) 국소 목표
            dist = ((tgt[:, :, None, :] - bxy[None, None]) ** 2).sum(-1)    # (n,b,K)
            cand = np.argpartition(dist, C, axis=-1)[..., :C]               # (n,b,C)
            bc = book[cand]                                                 # (n,b,C,3)
            c2, s2 = np.cos(th)[..., None], np.sin(th)[..., None]
            npos = pos[:, :, None] + np.stack([c2 * bc[..., 0] - s2 * bc[..., 1], s2 * bc[..., 0] + c2 * bc[..., 1]], -1)
            nth = th[..., None] + bc[..., 2]
            ncost = cost[..., None] + ((npos - g[:, None, None, t]) ** 2).sum(-1)
            bw = ncost.shape[1] * C
            fl = ncost.reshape(n, bw); keep = np.argsort(fl, axis=1)[:, :min(B, bw)]
            bi, ci = keep // C, keep % C
            r = np.arange(n)[:, None]
            pos = npos[r, bi, ci]; th = nth[r, bi, ci]; cost = fl[r, keep]
            hist = np.concatenate([hist[r, bi], cand[r, bi, ci][..., None]], -1)
        out[a:a + n] = hist[:, 0]
    return out


def residual_target(dec, gt):
    """'토큰 + 연속 보정': 단계별 전역 잔차 e_t = gt_t − dec_t (복호 위치에 더함). 정확한 e 면 바닥 = 0."""
    return gt - dec


def apply_residual(dec, res, clip=None, quant=None):
    r = res.copy()
    if clip is not None:
        r = np.clip(r, -clip, clip)
    if quant is not None:
        r = np.round(r / quant) * quant
    return dec + r


def anchor_add_plan_residual(cb, dec, plan):
    """(3a) 토큰 복호 + 배포 계획의 양자화 잔차: traj = dec + (plan − decode(tokenize(plan)))."""
    pt = np.stack([cb.tokenize(p.astype(np.float64)) for p in plan])
    return dec + (plan - cb.decode_batch(pt))


def anchor_snap_plan(dec, plan, r=0.25):
    """(3b) 단계별 |dec−plan| < r 이면 plan 위치로 스냅(토큰이 계획 모드와 일치할 때 연속 위치 사용)."""
    m = np.linalg.norm(dec - plan, axis=-1) < r
    return np.where(m[..., None], plan, dec)


def _floor_job(arg):
    import torch
    torch.set_num_threads(1)
    from tools.eval_nusc_planning import single_coll
    gt, trajs, fut = arg
    gc = single_coll(torch.as_tensor(gt).float().clone(), fut)
    return np.stack([(single_coll(torch.as_tensor(t).float().clone(), fut) & ~gc).numpy() for t in trajs]).astype(np.uint8), gc.numpy()


def floors(split):
    import torch
    z = np.load(os.path.join(W, f"act_s0_{split}.npz"))
    ev = z["ev"]; toks = z["tokens"][ev]; gt = z["gt"][ev].astype(np.float64); gtok = z["gt_tok"][ev]
    plan = z["plan_dep"][ev].astype(np.float64)
    cb = Codebook(SPECS["nusc"]["codebook"], SPECS["nusc"]["K"])
    fb = forward_stop_book(cb)
    dec = cb.decode_batch(gtok)
    btok = tokenize_beam(cb, gt)
    res = residual_target(dec, gt)
    V = {"base_greedy": dec,
         "1_forward_stop(위치 후처리, Δθ heading 의 위치 구현)": decode_with_book(fb, gtok),
         "2_resid_exact": apply_residual(dec, res),
         "2_resid_clip0.1": apply_residual(dec, res, clip=0.1),
         "2_resid_clip0.25": apply_residual(dec, res, clip=0.25),
         "2_resid_q0.01": apply_residual(dec, res, quant=0.01),
         "2_resid_q0.05": apply_residual(dec, res, quant=0.05),
         "2_resid_q0.01+fs": apply_residual(decode_with_book(fb, gtok), gt - decode_with_book(fb, gtok), quant=0.01),
         "3a_anchor_add_plan_resid": anchor_add_plan_residual(cb, dec, plan),
         "3b_anchor_snap_plan_r0.25": anchor_snap_plan(dec, plan, 0.25),
         "4_beam8": cb.decode_batch(btok),
         "4_beam8+fs": decode_with_book(fb, btok),
         "plan_dep(참고)": plan}
    names = list(V)
    dp = os.path.join(ROOT, f"results/nusc_teacher_rerank_20261201/dump_s0_{split}/dump.pt")
    d = torch.load(dp, map_location="cpu", weights_only=False)     # 저장소 자체 기록(신뢰), numpy 객체 포함
    fut = {s["token"]: s["fut"] for s in d["samples"]}; del d
    miss = [t for t in toks if t not in fut or fut[t] is None]
    if miss:
        raise RuntimeError(f"{split}: 미래 상자 없는 평가 표본 {len(miss)}")
    with get_context("fork").Pool(16) as pool:
        R = pool.map(_floor_job, [(gt[i], [V[k][i] for k in names], fut[t]) for i, t in enumerate(toks)], chunksize=32)
    C = np.stack([r[0] for r in R]); GC = np.stack([r[1] for r in R])
    out = dict(split=split, n_eval=int(ev.sum()), GT_self_col_pct=rate(GC.astype(bool)),
               note="GT 토큰 바닥(모델 없음). val 사용 = 코드북·평가기 진단, 선택·튜닝 아님. col = obj_box_col(%), judge 평균. L2 = [1s,2s,3s,avg] m.",
               options={})
    for j, k in enumerate(names):
        l2 = cum_avg(np.linalg.norm(V[k] - gt, axis=-1).mean(0), HZ)
        out["options"][k] = dict(L2=[round(v, 5) for v in l2], col_pct=rate(C[:, j].astype(bool)), n_coll_steps=int(C[:, j].sum()))
    a = np.abs(res); nr = np.linalg.norm(res, axis=-1)
    out["residual_abs_m"] = {q: dict(per_axis=float(np.percentile(a, q)), norm=float(np.percentile(nr, q))) for q in (50, 90, 99, 99.9)}
    out["residual_abs_m"]["max_norm"] = float(nr.max())
    out["beam_vs_greedy_token_change_frac"] = float((btok != gtok).mean())
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "floors":
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, "floor_options.json")
        allr = json.load(open(fp)) if os.path.exists(fp) else {}
        for sp in sys.argv[2:] or ["val", "train"]:
            allr[sp] = floors(sp)
            json.dump(allr, open(fp, "w"), indent=1, ensure_ascii=False)
            print(json.dumps(allr[sp], indent=1, ensure_ascii=False), flush=True)
    else:
        main()
