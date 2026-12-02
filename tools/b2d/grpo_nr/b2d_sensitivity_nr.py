# 수정(2026-12-02): B2D G0 민감도 → 시간 커널 w_f·축 책임 u_a — 새 파일. NAVSIM tools/navsim/grpo/sensitivity.py(무수정)의 절차·규칙을
#   B2D 보상(b2d_reward_nr)·T = 6 에 맞춘 판(사용자 규칙 12-02 18시: B2D = NAVSIM 레시피, 실패 국소화 커널은 같은 G0 규칙으로 B2D 에서 측정).
"""절차(NAVSIM sensitivity.py 와 같음, 학생 G0):
  1) 선별: 관문 덤프(train_loop_nr --gate-dump)의 g0_inputs.pkl 프레임을 seed 0 순열로 최대 --max-tokens 개. 프레임마다 상위 M 모드 μ 를 기준 궤적으로
     차선축 AR(1) 잡음(κ = G1 값, ρ 0.8, η = default_rng([seed, token_hash, mode]) (G, 6, 2))을 G 개 뽑아 채점, 주 실패 f*(NAVSIM
     advantage.primary_failure, 사람 필터 반영)가 있는 표본을 유형별 최대 --per-type 개(프레임 순서대로, 결정적).
  2) 측정: 고른 표본마다 혁신 η_{k,a} 를 ±1 바꾼 24 후보(k 0..5 × a 2 × 부호 2)를 다시 채점. 여유 m_f:
     collision → collision_time_s(첫 새 충돌 0.5(j+1), 없으면 3.0), ttc → ttc_time_s, offroad → drivable_margin_m. 감도 = |m(+1) − m(−1)| / 2.
  3) 커널(NAVSIM §4.2 선택지 (i)): S_{a,f}[Δ] 평균, shape_f = S_f / max S_f, u_a = 2 Σ_Δ S_{a,f} / Σ S_f, 표본 ≥ 50 → measured.
     Δ = −5..5 만 측정 가능(T = 6). 출력 shape 는 NAVSIM 형식 15 칸(Δ = −7..7) — 측정 안 된 Δ 는 가장 가까운 측정 Δ 로 채우고 filled_delta 에 기록.
  direction·red_light 는 B2D 에서 계산 불가 → 표본 0 → prior(어차피 주 실패로 나오지 않음).
실행(hipad_bw env, CPU): python tools/b2d/grpo_nr/b2d_sensitivity_nr.py --gates <dir> --workers 16
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import pickle
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parents[2]
for p in (ROOT, ROOT / "tools" / "navsim" / "grpo", ROOT / "tools" / "b2d" / "grpo", HERE):
    sys.path.insert(0, str(p))
import ar1  # noqa: E402
import b2d_adv_nr as ADN  # noqa: E402
import b2d_reward_nr as RWN  # noqa: E402

T = 6
KT = ADN.KTYPES
MARGIN = {"collision_front": "collision_time_s", "collision_side": "collision_time_s", "ttc": "ttc_time_s",
          "offroad": "drivable_margin_m", "direction": None, "red_light": None}
FCOL = {"collision_front": 0, "collision_side": 0, "ttc": 1, "offroad": 2}
MIN_N = 50


def _score(fr, cands):
    return RWN.frame_metrics(cands, fr["gt"], fr["boxes"], fr["attr"], fr["segs"], fr["ego"], None, None, None, c_terms=False)


def _screen(args):
    fr, kappa, G, seed = args
    sig = ar1.sigma_table(kappa, T)
    cands, meta = [], []
    for q in range(len(fr["mu"])):
        rng = np.random.default_rng([int(seed), ar1.token_hash(fr["tok"]), q])
        eta = rng.standard_normal((G, T, 2))
        for g in range(G):
            cands.append(ar1.sample_tau(fr["mu"][q], fr["E"][q], sig, eta[g]))
            meta.append(dict(q=q, eta=eta[g]))
    o = _score(fr, np.stack(cands))
    found = []
    for k, mt in enumerate(meta):
        f, jf = ADN.primary_failure(o["fail_idx"][k], o["fail_wp"][k], bool(o["coll_front"][k]))
        if f is not None:
            found.append(dict(tok=fr["tok"], ftype=f, jf=jf, **mt))
    return fr["tok"], found


def _measure(args):
    fr, s, kappa = args
    sig = ar1.sigma_table(kappa, T)
    tau0, E = fr["mu"][s["q"]], fr["E"][s["q"]]
    cands = [ar1.sample_tau(tau0, E, sig, s["eta"])]
    idx = []
    for k in range(T):
        for a in range(2):
            for sg in (1.0, -1.0):
                e = s["eta"].copy()
                e[k, a] += sg
                cands.append(ar1.sample_tau(tau0, E, sig, e))
                idx.append((k, a, sg))
    o = _score(fr, np.stack(cands))
    f = s["ftype"]
    col, mk = FCOL[f], MARGIN[f]
    base_state = int(o["fail_wp"][0, col])
    base_f, _ = ADN.primary_failure(o["fail_idx"][0], o["fail_wp"][0], bool(o["coll_front"][0]))
    mv = {it: (float(o[mk][j + 1]), int(o["fail_wp"][j + 1, col])) for j, it in enumerate(idx)}
    sens, flip = np.zeros((T, 2)), np.zeros((T, 2))
    for k in range(T):
        for a in range(2):
            (mp_, sp), (mm, sm) = mv[(k, a, 1.0)], mv[(k, a, -1.0)]
            sens[k, a] = abs(mp_ - mm) / 2
            flip[k, a] = ((sp != base_state) + (sm != base_state)) / 2
    return dict(tok=s["tok"], ftype=f, jf=s["jf"], sens=sens, flip=flip, repro=(base_f == f))


def _spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x[ok])).astype(float)
    ry = np.argsort(np.argsort(y[ok])).astype(float)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def type_entry(rs, w0, min_n=MIN_N):
    """NAVSIM sensitivity._type_entry 와 같은 규칙(T = 6, 15 칸 Δ = −7..7 형식)."""
    n = len(rs)
    e = dict(n=n, status="measured" if n >= min_n else "prior")
    if n == 0:
        return e
    S_a = np.full((15, 2), np.nan)
    F = np.full(15, np.nan)
    cnt = np.zeros(15, int)
    for d in range(-7, 8):
        vals, fl = [], []
        for r in rs:
            k = r["jf"] + d
            if 0 <= k < T:
                vals.append(r["sens"][k]); fl.append(r["flip"][k].mean())
        cnt[d + 7] = len(vals)
        if vals:
            S_a[d + 7] = np.mean(vals, 0); F[d + 7] = np.mean(fl)
    S = S_a.sum(-1)
    meas = np.isfinite(S)
    Sf, Saf, filled = S.copy(), S_a.copy(), []
    mi = np.nonzero(meas)[0]
    for i in np.nonzero(~meas)[0]:
        j = mi[np.argmin(np.abs(mi - i))]
        Sf[i], Saf[i] = S[j], S_a[j]
        filled.append(int(i - 7))
    mx = Sf.max()
    if mx <= 0:
        e.update(status="prior", note="모든 Δ 감도 0 — 커널 정의 불가(사전 커널 사용)")
        return e
    shape = Sf / mx
    tot = Saf[meas].sum(0)
    u = 2 * tot / tot.sum()
    wfl = np.maximum(w0, shape)
    smin = S[meas].min()
    e.update(shape=shape.tolist(), u=dict(lon=float(u[0]), lat=float(u[1])), S_axis=Saf.tolist(), count_per_delta=cnt.tolist(),
             filled_delta=filled, max_min_ratio_S=float(S[meas].max() / smin) if smin > 0 else float("inf"),
             max_min_ratio_w=float(wfl.max() / wfl.min()), flat=bool((wfl.max() / wfl.min()) < 1.5),
             flip_rate=np.where(np.isfinite(F), F, -1).tolist(), spearman_S_vs_flip=_spearman(S, F),
             repro_frac=float(np.mean([r["repro"] for r in rs])),
             low_count_delta=[int(i - 7) for i in range(15) if 0 < cnt[i] < 10])
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gates", required=True, help="관문 폴더(g1.json, g0_inputs.pkl) → g0_kernel.json 을 같은 곳에 쓴다")
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--per-type", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=4000)   # NAVSIM sensitivity.py 기본값(덤프 전체)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.workers > 16:
        raise SystemExit("워커 상한 16")
    gd = Path(a.gates)
    g1 = json.loads((gd / "g1.json").read_text())
    if g1.get("decision") != "go":
        raise SystemExit(f"G1 {g1.get('decision')}")
    kappa = float(g1["kappa"])
    with open(gd / "g0_inputs.pkl", "rb") as fp:   # train_loop_nr 가 쓴 자체 산출물
        d = pickle.load(fp)
    rows = d["rows"]
    order = np.random.default_rng(a.seed).permutation(len(rows))[:a.max_tokens]
    frames = [rows[i] for i in order]
    byk = {fr["tok"]: fr for fr in frames}
    t0 = time.time()
    ctx = get_context("spawn")
    with ctx.Pool(a.workers, initializer=RWN.worker_init, initargs=(str(ROOT),)) as pool:
        found = dict(pool.map(_screen, [(fr, kappa, a.G, a.seed) for fr in frames], chunksize=4))
        picked = {f: [] for f in KT}
        n_samples = 0
        for fr in frames:                                  # 순열 순서대로 결정적
            for s in found[fr["tok"]]:
                n_samples += 1
                if len(picked[s["ftype"]]) < a.per_type:
                    picked[s["ftype"]].append(s)
        print(f"[선별] 프레임 {len(frames)}, 실패 표본 {n_samples}, 유형별 {({k: len(v) for k, v in picked.items()})} "
              f"{time.time() - t0:.0f}s", flush=True)
        jobs = [(byk[s["tok"]], s, kappa) for f in KT for s in picked[f]]
        res = pool.map(_measure, jobs, chunksize=2)
    w0 = ADN.AD.W0
    types = {f: type_entry([r for r in res if r["ftype"] == f], w0) for f in KT}
    for f in KT:
        types[f]["margin"] = MARGIN[f]
    out = dict(label="학생(B2D)", w0=w0, rule="docs/c3_grpo_design.md §4.2 선택지 (i) — NAVSIM sensitivity.py 와 같은 규칙(T=6)",
               meta=dict(bases="student_dump", kappa=kappa, G=a.G, seed=a.seed, tokens_screened=len(frames),
                         samples_screened=len(frames) * d["M"] * a.G, failing_samples=n_samples, per_type_cap=a.per_type,
                         init_ckpt=d.get("init_ckpt"), date=time.strftime("%F"), seconds=time.time() - t0),
               coll_margin="time", types=types)
    np.savez(gd / "g0_raw.npz", ftype=np.array([r["ftype"] for r in res]), jf=np.array([r["jf"] for r in res]),
             sens=np.stack([r["sens"] for r in res]) if res else np.zeros((0, T, 2)),
             flip=np.stack([r["flip"] for r in res]) if res else np.zeros((0, T, 2)))
    (gd / "g0_kernel.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for f in KT:
        e = types[f]
        print(f, e["status"], e["n"], e.get("u"), np.round(e.get("shape", []), 2).tolist())
    ADN.load_kernel(gd / "g0_kernel.json")     # advantage 가 읽을 수 있는지 확인(형식 오류면 예외)


if __name__ == "__main__":
    main()
