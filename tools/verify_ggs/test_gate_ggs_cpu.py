# 신규(2026-12-01): GGS-G1 판정 스크립트(tools/navsim/ggs/gate_ggs.py) CPU 단위 시험 — 가짜 덤프·채점(9,002 token, 로그 300 개)을 임시 폴더에 써서
#   main 전체 경로(적재·token 단언·지표·규칙 1–4·판정 문구)를 확인한다. GPU 안 씀.
#   사용: PYTHONPATH=. python tools/verify_ggs/test_gate_ggs_cpu.py
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "tools", "navsim", "ggs"))
import gate_ggs as GG  # noqa: E402

FAIL = []
N, NL = 9002, 300
NAMES = ["no_at_fault_collisions", "drivable_area_compliance", "driving_direction_compliance", "traffic_light_compliance", "ego_progress",
         "time_to_collision_within_bound", "lane_keeping", "history_comfort"]


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAIL.append(name)


def write(d, ep, sel, veto, nc_top=None, seed=0):
    """ep (N,16) EPDMS ∈ [0,1]. nc_top: top1 후보 NC 값(N,) — None 이면 1."""
    os.makedirs(os.path.join(d, "score"), exist_ok=True)
    rng = np.random.default_rng(seed)
    toks = np.array([f"t{i:05d}" for i in range(N)]); logs = np.array([f"log{i % NL:03d}" for i in range(N)])
    sub = np.ones((N, 16, 8))
    if nc_top is not None:
        sub[np.arange(N), sel, 0] = nc_top
    modes = rng.normal(size=(N, 16, 8, 2)).astype(np.float32)
    np.savez(os.path.join(d, "modes.npz"), tokens=toks, frame_tokens=toks, sel=sel, veto16=veto, modes16=modes)
    np.savez(os.path.join(d, "score", "scores.npz"), tokens=toks, sel=sel, epdms=ep, subscores=sub, subscore_names=np.array(NAMES), log_name=logs)


def scenario(root, shift, nc_drop=0.0, bad_tokens=False):
    """shift[arm] = (seed 별 oracle_nv 이동(점수 단위 ×1/100), top1 이동). none = 기준."""
    rng = np.random.default_rng(0)
    base = rng.uniform(0.5, 0.9, size=(N, 16))
    sel = rng.integers(0, 16, size=N); veto = np.zeros((N, 16), bool)
    for s in (0, 1, 2):
        for arm, (dO, dT) in shift.items():
            ep = base.copy()
            best = ep.argmax(1)
            ep[np.arange(N), best] += dO[s] / 100                 # oracle_nv = 최대 후보
            if arm != "none":
                ep[np.arange(N), sel] += dT[s] / 100 * (sel != best)
            d = os.path.join(root, "none" if arm == "none" else "ggs", "dump", f"{'mf' if arm == 'none' else arm}_s{s}")
            nc = None if arm != "G" or nc_drop == 0 else np.where(np.arange(N) % 100 < nc_drop * 100, 0.0, 1.0)
            write(d, np.clip(ep, 0, 1.5), sel, veto, nc)
    if bad_tokens:
        z = dict(np.load(os.path.join(root, "ggs", "dump", "Goff_s1", "modes.npz")))
        z["tokens"] = z["tokens"][::-1].copy()
        np.savez(os.path.join(root, "ggs", "dump", "Goff_s1", "modes.npz"), **z)


def run(root):
    out = os.path.join(root, "dec.json")
    p = subprocess.run([sys.executable, "tools/navsim/ggs/gate_ggs.py", "--root", os.path.join(root, "ggs"), "--none-root", os.path.join(root, "none"),
                        "--out", out], capture_output=True, text=True)
    return p.returncode, (json.load(open(out)) if p.returncode == 0 else p.stderr[-400:])


def main():
    z3 = (0.0, 0.0, 0.0)
    good = dict(none=(z3, z3), G=((0.6, 0.5, 0.7), (0.0, 0.0, 0.0)), Gshuf=((0.2, 0.2, 0.2), z3), Goff=((0.1, 0.1, 0.1), z3))
    with tempfile.TemporaryDirectory() as d:
        scenario(d, good)
        rc, R = run(d)
        check("G1 모두 충족 → PASS", rc == 0 and R["pass_GGS_G1"] and R["c1"]["pass_"] and R["c2"]["pass_"] and R["c3"]["pass_"] and R["c4"]["pass_"],
              str(R["decision"] if rc == 0 else R))
        check("G1b 지표 값: 평균 Δoracle_nv(G−none) = +0.60, Δ(G−Goff) = +0.50", rc == 0 and abs(R["c1"]["mean_d_oracle_nv"] - 0.6) < 1e-6
              and abs(R["c2"]["arms"]["Goff"]["mean"] - 0.5) < 1e-6, f"{R['c1']['mean_d_oracle_nv']:.6f}")
    with tempfile.TemporaryDirectory() as d:
        scenario(d, dict(good, Goff=((0.55, 0.5, 0.65), z3)))
        rc, R = run(d)
        check("G2 효과 통과·교사 끔 대비 < 0.15 → FAIL(교사 기여 아님)", rc == 0 and R["c1"]["pass_"] and not R["c2"]["pass_"]
              and not R["pass_GGS_G1"] and "교사 기여 아님" in R["decision"])
    with tempfile.TemporaryDirectory() as d:
        scenario(d, dict(good, G=((1.0, -0.05, 1.0), z3)))
        rc, R = run(d)
        check("G3 평균 ≥ 0.30 이나 한 시드 < 0 → 1 불통과", rc == 0 and not R["c1"]["pass_"] and not R["pass_GGS_G1"])
    with tempfile.TemporaryDirectory() as d:
        scenario(d, dict(good, G=((0.6, 0.5, 0.7), (-0.3, -0.3, -0.3))))
        rc, R = run(d)
        check("G4 평균 Δtop1 < −0.10 → 1 불통과", rc == 0 and not R["c1"]["pass_"], f"{R['c1']['mean_d_top1']:.3f}" if rc == 0 else R)
    with tempfile.TemporaryDirectory() as d:
        scenario(d, good, nc_drop=0.01)
        rc, R = run(d)
        check("G5 top1 NC 1 %p 하락 → 4 불통과", rc == 0 and not R["c4"]["pass_"] and abs(R["c4"]["mean"] + 100.0 * int((np.arange(N) % 100 < 1).sum()) / N) < 1e-9, f"{R['c4']['mean'] if rc == 0 else R}")
    with tempfile.TemporaryDirectory() as d:
        scenario(d, good, bad_tokens=True)
        rc, R = run(d)
        check("G6 군 사이 token 순서가 다르면 예외(판정 안 함)", rc != 0 and "token" in str(R))
    # 부트스트랩 식
    logs = np.array([f"l{i % 7}" for i in range(70)])
    delta = np.where(np.arange(70) % 7 == 0, 5.0, 0.1)
    v = GG.boot_pct(delta, logs, n=10000, pct=0.83)
    u, inv = np.unique(logs, return_inverse=True)
    s, c = np.bincount(inv, weights=delta), np.bincount(inv)
    idx = np.random.default_rng(0).integers(0, len(u), size=(10000, len(u)))
    man = np.percentile(s[idx].sum(1) / c[idx].sum(1), 0.83)
    check("G7 로그 단위 부트스트랩 = 수동 계산(10,000 회, 0.83 백분위, 시드 0)", abs(v - man) < 1e-12, f"{v:.4f}")
    v2 = GG.boot_pct(np.where(np.arange(70) % 7 == 0, 5.0, -0.5), logs)
    check("G8 한 로그에 몰린 이득(평균 > 0)은 0.83 백분위 ≤ 0 → 3 불통과 조건 작동", v2 <= 0, f"{v2:.3f}")
    print("\n결과:", "모두 통과" if not FAIL else f"실패 {len(FAIL)} 개: {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
