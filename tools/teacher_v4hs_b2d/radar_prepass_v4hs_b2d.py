# 수정(2026-12-04): 센서 감독 교사 v4HS B2D 판 — 새 파일(CPU). 레이더 h5 읽기 전용 전처리(h5py 는 hugsim env 에만 있어 그 env 의 python 으로 실행,
#   패키지 설치 없음). 센서는 교사 SFT 감독 정답으로만 쓰고 어떤 모델의 입력도 아니다.
"""표본(data/vla_teacher/v4h_b2d/teacher_gt_b2d_train.jsonl 순서)마다 레이더 5 개(RADAR_FRONT, _FRONT_LEFT, _FRONT_RIGHT, _BACK_LEFT,
_BACK_RIGHT)의 현재 프레임 + 0.25 s 안 과거 프레임(10 Hz → frame−1, −2) 점을 현재 프레임 자차(CARLA ego: x 전방·y 오른쪽·z 위) 좌표로 만든다.
- h5 열 = [depth, altitude, azimuth, velocity] (bench2drive sensor_interface: CARLA raw [vel, az, alt, depth] 를 np.flip; 검사: 정지 점에서
  측면 레이더 상관 1.000 은 이 순서에서만 나옴). velocity = 센서 기준 시선 상대 속도(+ = 멀어짐, 정지 점 검사로 확인).
- 절대 시선 속도(nuScenes vx_comp 기반 v·u 와 같은 양): v_abs3 = v_rel + v_s·u3, v_s = [speed, 0, 0] + ω × r_s, ω = (0, 0, dθ/dt)
  (dθ/dt = 같은 clip 의 anno theta 중앙 차분; 87 프레임 정지 점 검사에서 잔차 중앙값 0.150 m/s — 보정 없음 0.315, anno angular_velocity 0.178).
  수평 속도 가정에서 BEV v·u = v_abs3 / cos(앙각) (앙각 = 자차 좌표 u3 의 z 성분, |앙각| ≤ 15° 레이더 시야라 cos ≥ 0.96).
- 과거 프레임 점: world2radar(과거)⁻¹ → world2radar(현재 같은 레이더) → radar2ego(현재)로 자차 운동 보정, 점 위치를 시선 방향으로
  v_abs × Δt 만큼 앞당김(nuScenes 판 '측정 속도 × Δt' 규칙의 시선 성분판 — CARLA 레이더는 시선 속도만 준다).
출력: data/vla_teacher/v4hs_b2d/radar_train.pkl {token: dict(p (N,3) f32 현재 자차, o (N,3) f32 레이더 원점 현재 자차, vr (N,) f32 BEV v·u,
      key (N,) bool 현재 프레임 여부)}, radar_train.json(통계)
사용: nice -n 19 /home1/irteam/data-vol1/anaconda3/envs/hugsim/bin/python tools/teacher_v4hs_b2d/radar_prepass_v4hs_b2d.py [--limit n] [--jobs 16]"""
import argparse
import gzip
import json
import os
import pickle
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "data/vla_teacher/v4h_b2d/teacher_gt_b2d_train.jsonl")
OUT = os.path.join(ROOT, "data/vla_teacher/v4hs_b2d")
RADARS = ["RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"]
DT = 0.1                 # B2D 10 Hz
N_PAST = 2               # 0.25 s 안: frame−1(0.1 s)·−2(0.2 s)
_A = {}


def anno(clip, i):
    k = (clip, i)
    if k not in _A:
        p = os.path.join(ROOT, "data/bench2drive/v1", clip, "anno", f"{i:05d}.json.gz")
        _A[k] = json.load(gzip.open(p)) if os.path.exists(p) else None
        if len(_A) > 64:
            _A.pop(next(iter(_A)))
    return _A[k]


def _th(a):
    return a["theta"] if a is not None and a.get("theta") is not None and np.isfinite(a["theta"]) else None


def yaw_rate(clip, i):
    # 수정(2026-12-04): B2D anno 일부 프레임 theta = NaN(데이터 결함, 10 표본·5 clip) → 유한한 theta 쌍만 쓴다(중앙 → 한쪽 → anno angular_velocity).
    t0, t1, tc = _th(anno(clip, i - 1)), _th(anno(clip, i + 1)), _th(anno(clip, i))
    if t0 is not None and t1 is not None:
        return float(np.angle(np.exp(1j * (t1 - t0)))) / (2 * DT), "central"
    if tc is not None and (t1 is not None or t0 is not None):
        a, b = (tc, t1) if t1 is not None else (t0, tc)
        return float(np.angle(np.exp(1j * (b - a)))) / DT, "onesided"
    w = float(anno(clip, i)["angular_velocity"][2])
    if not np.isfinite(w):
        raise ValueError(f"{clip}/{i}: 각속도를 정할 유한한 값이 없다")
    return w, "angvel"


def _sample(k):
    import h5py
    tok = _G["toks"][k]
    clip, fr = tok.split("/"); i = int(fr)
    ac = anno(clip, i)
    P, O, V, K = [], [], [], []
    st = dict(yaw="", n_key=0, n_past=0)
    for back in range(N_PAST + 1):
        j = i - back
        hp = os.path.join(ROOT, "data/bench2drive/v1", clip, "radar", f"{j:05d}.h5")
        aj = anno(clip, j)
        if j < 0 or aj is None or not os.path.exists(hp):
            continue
        w, how = yaw_rate(clip, j)
        if back == 0:
            st["yaw"] = how
        with h5py.File(hp, "r") as f:
            for rn in RADARS:
                d = f[rn.lower()][()].astype(np.float64)
                if len(d) == 0:
                    continue
                Tj = np.asarray(aj["sensors"][rn]["radar2ego"], np.float64)
                dep, alt, az, vrel = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
                ur = np.stack([np.cos(alt) * np.cos(az), np.cos(alt) * np.sin(az), np.sin(alt)], 1)   # 레이더 좌표 단위 벡터
                ue = ur @ Tj[:3, :3].T                                                              # 그 프레임 자차 좌표
                if not np.isfinite(aj["speed"]):
                    raise ValueError(f"{clip}/{j}: anno speed 비유한")
                vs = np.array([aj["speed"], 0.0, 0.0]) + np.cross([0.0, 0.0, w], Tj[:3, 3])
                vabs3 = vrel + ue @ vs
                cosel = np.sqrt(np.clip(1.0 - ue[:, 2] ** 2, 1e-6, 1.0))
                vr = vabs3 / cosel
                pr = ur * dep[:, None]                                                              # 레이더 좌표 점
                if back:   # 과거 → 세계 → 현재 같은 레이더 → 현재 자차, 시선 방향 v_abs·Δt 앞당김
                    pr = pr + ur * (vabs3 * back * DT)[:, None]
                    Wj = np.asarray(aj["sensors"][rn]["world2radar"], np.float64)
                    Wc = np.asarray(ac["sensors"][rn]["world2radar"], np.float64)
                    M = Wc @ np.linalg.inv(Wj)
                    pr = pr @ M[:3, :3].T + M[:3, 3]
                    oc = M[:3, 3]                                                                   # 과거 레이더 원점(현재 레이더 좌표)
                else:
                    oc = np.zeros(3)
                Tc = np.asarray(ac["sensors"][rn]["radar2ego"], np.float64)
                pe = pr @ Tc[:3, :3].T + Tc[:3, 3]
                oe = Tc[:3, :3] @ oc + Tc[:3, 3]
                P.append(pe); O.append(np.repeat(oe[None], len(pe), 0)); V.append(vr); K.append(np.full(len(pe), back == 0))
                st["n_key" if back == 0 else "n_past"] += len(pe)
    if P:
        out = dict(p=np.concatenate(P).astype(np.float32), o=np.concatenate(O).astype(np.float32),
                   vr=np.concatenate(V).astype(np.float32), key=np.concatenate(K))
    else:
        out = dict(p=np.zeros((0, 3), np.float32), o=np.zeros((0, 3), np.float32), vr=np.zeros(0, np.float32), key=np.zeros(0, bool))
    return k, tok, out, st


_G = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    if a.jobs > 16:
        raise SystemExit("작업자 ≤ 16(12-04 부하 규칙)")
    t0 = time.time()
    toks = [json.loads(l)["token"] for l in open(SRC)]
    if a.limit:
        toks = toks[:a.limit]
    _G["toks"] = toks
    res, S = {}, []
    with Pool(a.jobs) as pool:
        for c, (k, tok, o, st) in enumerate(pool.imap_unordered(_sample, range(len(toks)), chunksize=8)):
            res[tok] = o; S.append(st)
            if (c + 1) % 5000 == 0:
                print(f"  {c + 1}/{len(toks)} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    sfx = f"_limit{a.limit}" if a.limit else ""
    pickle.dump(res, open(os.path.join(OUT, f"radar_train{sfx}.pkl.tmp"), "wb"), protocol=4)
    os.replace(os.path.join(OUT, f"radar_train{sfx}.pkl.tmp"), os.path.join(OUT, f"radar_train{sfx}.pkl"))
    nf = sum(int((~np.isfinite(res[t]["vr"])).sum() + (~np.isfinite(res[t]["p"])).sum()) for t in toks)
    if nf:
        raise SystemExit(f"비유한 레이더 값 {nf} — 원인 진단 필요(건너뛰지 않음)")
    vk = np.concatenate([res[t]["vr"][res[t]["key"]] for t in toks])
    st = dict(samples=len(toks), n_key=int(sum(s["n_key"] for s in S)), n_past=int(sum(s["n_past"] for s in S)),
              yaw_rate_source={h: sum(s["yaw"] == h for s in S) for h in ("central", "onesided", "angvel", "")},
              key_vr_abs_q=[float(x) for x in np.percentile(np.abs(vk), [50, 90, 99])] if len(vk) else None,
              frac_key_abs_vr_ge_0p5=float(np.mean(np.abs(vk) >= 0.5)) if len(vk) else None, seconds=round(time.time() - t0, 1))
    json.dump(st, open(os.path.join(OUT, f"radar_train{sfx}.json"), "w"), indent=1)
    print(json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
