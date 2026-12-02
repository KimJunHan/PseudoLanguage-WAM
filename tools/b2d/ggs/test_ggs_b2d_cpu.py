# 신규(2026-12-01): B2D GGS 준비 도구 CPU 시험(작음, GPU 없음). 기존 소스 무수정 — ggs_teacher 는 import 만.
#   1) 실제 교사 답 몇 개 파싱 → 배열 모양·nan 규칙
#   2) 합성 답(build_answer)으로 좌표 변환 확인: 교사 (x 오른쪽, y 전방) → ego_flu (x 전방, y 왼쪽), 방위·미래·지도 부호
#      + teacher_gaussians 가 지도 Gaussian 을 왼쪽(+y)에 두는지
#   3) compensate_geom: 항등·전진·좌이동·회전
#   4) lidar_to_flu_T 일관성(무작위 강체)
#   5) npz 행 = 재부호화
#   6) 실제 val 자료: 키프레임 교사 답을 3 프레임 뒤(0.3 s)로 옮길 때 보상 有/無 의 GT 정렬(최근접 같은 클래스 거리 중앙값)
#   사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/ggs/test_ggs_b2d_cpu.py [--geom results/ggs_b2d_20261201/teacher_geom_b2d.npz]
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_teacher_geom_b2d as G  # noqa: E402


def t1_parse(n=5):
    G.configure()
    f = sorted(__import__("glob").glob(os.path.join(G.INDEX, "teacher_*.jsonl")))[0]
    for k, line in enumerate(open(f)):
        if k >= n:
            break
        d = json.loads(line)
        p = G.B.parse_answer(d["gen_text"])
        o, m, c9 = G.encode_b2d(p)
        assert o.shape == (8, 16) and m.shape == (17,) and c9.shape == (8,)
        nv = len(p["objects"])
        assert (o[:nv, 0] == 1).all() and (o[nv:, 0] == 0).all()
        assert np.isnan(o[nv:, 6]).all() and np.isnan(o[nv:, 9:15]).all() and (o[nv:, 15] == 4).all() and (c9[nv:] == -1).all()
        for j, ob in enumerate(p["objects"]):
            assert np.isclose(o[j, 2], ob["lon"]) and np.isclose(o[j, 3], -ob["lat"])
            assert (ob["heading"] is None) == bool(np.isnan(o[j, 6]))
        assert m[0] == 1 and np.isfinite(m[[1, 2, 3, 16]]).all()
    return "ok"


def _synth():
    obj = dict(name="truck", sector="front-right", lat=3.0, lon=10.0, length=8.0, width=2.5, heading="right", motion="moving",
               vel_sector="right", speed=2.0, fut=[[1.0, 2.0], [2.0, 4.0], None], ttc="2_4")
    cone = dict(name="traffic_cone", sector="left", lat=-4.0, lon=0.5, length=0.5, width=0.5, heading=None, motion="static",
                vel_sector=None, speed=0.0, fut=[[0.0, 0.0]] * 3, ttc=None)
    lanes = {str(y): dict(div_l=1.5, div_r=2.0, bnd_l=None, bnd_r=5.0) for y in (0, 10, 20)}
    mp = dict(ped_crossing=None, n_divider=3, n_boundary=1, lanes=lanes, free_dist=30.0)
    toks = [0] * 6
    txt = G.B.build_answer([cone, obj], mp, dict(longitudinal="keep speed", lateral="go straight"), toks)
    return G.B.parse_answer(txt)


def t2_synth():
    G.configure()
    p = _synth()
    o, m, c9 = G.encode_b2d(p)
    tr = 1   # 거리순: cone(4.0) → truck(10.4)
    assert c9[tr] == G.B.DET_CLASSES.index("truck") and o[tr, 1] == 0
    assert np.allclose(o[tr, 2:4], [10.0, -3.0]), o[tr, 2:4]                  # 오른쪽 3 m → y_e = −3
    assert np.isclose(o[tr, 6], -np.pi / 2)                                     # 'right' 를 향함 → ego_flu yaw −90°
    assert np.allclose(o[tr, 9:13], [2.0, -1.0, 4.0, -2.0]) and np.isnan(o[tr, 13:15]).all()
    assert o[tr, 7] == 1 and o[tr, 8] == 2.0 and o[tr, 15] == 1
    assert np.allclose(o[0, 2:4], [0.5, 4.0]) and np.isnan(o[0, 6]) and o[0, 1] == 3 and o[0, 15] == 4
    assert m[4] == 1.5 and m[5] == 2.0 and np.isnan(m[6]) and m[7] == 5.0 and m[1] == 30.0
    # teacher_gaussians: 지도 div_l → +y(왼쪽), div_r → −y
    sys.path.insert(0, G.ROOT)
    import torch
    from projects.mmdet3d_plugin.models.decoder.noise_t.ggs_teacher import teacher_gaussians
    calib = dict(sig_r=[0.3, 0.02], sig_t=[0.3, 0.01], sig_fut=0.5, z_center=[-1.0] * 7, height=[1.5] * 7,
                 range_edges=[0.0, 10.0, 20.0, 30.0, 1000.0], obj_logit0=[[0.0] * 4] * 7, map_sig_lat=[0.3, 0.3],
                 map_sig_long=2.89, map_logit0=[0.0, 0.0])
    gs = teacher_gaussians(torch.tensor(o[None]).float(), torch.tensor(m[None]).float(), calib)
    mm = gs["map_mean3"][0].numpy()
    assert np.allclose(mm[0], [0.0, 1.5, 0.0]) and np.allclose(mm[1], [0.0, -2.0, 0.0]) and np.allclose(mm[3], [0.0, -5.0, 0.0])
    assert not bool(gs["map_valid"][0, 2]) and np.allclose(mm[4][:2], [10.0, 1.5])
    kn = gs["obj_knots"][0, tr].numpy()
    assert np.allclose(kn, [[10, -3], [12, -4], [14, -5], [14, -5]]), kn      # 3 s 미상 → 이동 물체는 마지막 위치 유지
    return "ok"


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def t3_comp():
    G.configure()
    o, m, _ = G.encode_b2d(_synth())
    o2, m2 = G.compensate_geom(o, m, np.eye(3))
    assert np.allclose(np.nan_to_num(o2, nan=-9), np.nan_to_num(o, nan=-9)) and np.allclose(np.nan_to_num(m2, nan=-9), np.nan_to_num(m, nan=-9))
    # 자차가 2 m 전진: 현재 = kf − (2,0)
    T = np.array([[1, 0, -2.0], [0, 1, 0], [0, 0, 1]])
    o2, m2 = G.compensate_geom(o, m, T)
    assert np.allclose(o2[1, 2:4], [8.0, -3.0]) and np.allclose(o2[1, 9:11], o[1, 9:11]) and np.isclose(m2[4], 1.5)
    # 자차가 0.5 m 왼쪽으로: 왼쪽 표시선 1.5 → 1.0, 오른쪽 2.0 → 2.5
    T = np.array([[1, 0, 0.0], [0, 1, -0.5], [0, 0, 1]])
    o2, m2 = G.compensate_geom(o, m, T)
    assert np.isclose(m2[4], 1.0) and np.isclose(m2[5], 2.5) and np.isclose(m2[7], 5.5) and np.isnan(m2[6])
    # 자차가 왼쪽으로 90° 회전(현재 = R(−90°)·kf): 앞 10 m → 오른쪽 10 m(y = −10)
    T = np.eye(3); T[:2, :2] = _rot(-np.pi / 2)
    o2, _ = G.compensate_geom(o, m, T)
    assert np.allclose(o2[1, 2:4], [-3.0, -10.0]) and np.isclose(abs(o2[1, 6]), np.pi), o2[1]
    return "ok"


def t4_frames():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.uniform(-np.pi, np.pi); t = rng.normal(size=2) * 5
        Tl = np.eye(4); Tl[:2, :2] = _rot(a); Tl[:2, 3] = t
        p_l = rng.normal(size=2) * 10
        q_l = Tl[:2, :2] @ p_l + Tl[:2, 3]
        Tf = G.lidar_to_flu_T(Tl)
        p_e = np.array(G.t2e(*p_l)); q_e = np.array(G.t2e(*q_l))
        assert np.allclose(Tf[:2, :2] @ p_e + Tf[:2, 2], q_e)
        assert np.allclose(G.R_L_E @ p_e, p_l)                                # ego_flu → 라이다
    return "ok"


def t5_npz(geom, n=200):
    G.configure()
    z = np.load(geom)
    toks = z["tokens"].astype(str)
    idx = {t: i for i, t in enumerate(toks)}
    rec = G.read_index(G.INDEX, set(toks[:: max(1, len(toks) // n)]))
    for t, (te, pa, txt, _, _) in rec.items():
        o, m, c9 = G.encode_b2d(G.B.parse_answer(txt))
        i = idx[t]
        assert np.array_equal(np.nan_to_num(z["obj"][i], nan=-99), np.nan_to_num(o.astype(np.float32), nan=-99))
        assert np.array_equal(np.nan_to_num(z["mp"][i], nan=-99), np.nan_to_num(m.astype(np.float32), nan=-99))
        assert np.array_equal(z["cls_b2d"][i], c9) and z["teacher"][i] == te and z["part"][i] == pa
    assert z["obj"].shape[1:] == (8, 16) and z["mp"].shape[1:] == (17,) and z["kf_lidar2world"].shape == (len(toks), 4, 4)
    return f"ok ({len(rec)} 행)"


def t6_comp_real(geom, lag=3, max_tok=1500):
    """val 키프레임 교사 답 → lag 프레임 뒤 GT 와 정렬. 보상 없음(키프레임 좌표 그대로) vs compensate_geom."""
    z = np.load(geom)
    toks, obj, mp, L2W = z["tokens"].astype(str), z["obj"], z["mp"], z["kf_lidar2world"]
    infos, key = G.load_infos(("val",))
    va = infos["val"]
    d0, d1, nmov = [], [], 0
    sel = [i for i, p in enumerate(z["part"].astype(str)) if p.startswith("val.")][:max_tok]
    for i in sel:
        clip, kf = toks[i].rsplit("/", 1)
        k2 = (clip, int(kf) + lag)
        if k2 not in key:
            continue
        inf = va[key[k2][1]]
        T_l = inf["sensors"]["LIDAR_TOP"]["world2lidar"] @ L2W[i]                  # 키프레임 라이다 → 현재 라이다
        if np.linalg.norm(T_l[:2, 3]) < 0.5:
            continue                                                               # 정지 구간은 보상 차이 없음(비교 대상만 고름, 자료 버림 아님)
        nmov += 1
        o2, _ = G.compensate_geom(obj[i], mp[i], G.lidar_to_flu_T(T_l))
        gb, gn = G.gt_lidar(inf)
        if len(gb) == 0:
            continue
        gxy = np.stack([gb[:, 1], -gb[:, 0]], 1)
        gc = np.array([G.B2D_TO_7[n] for n in gn])
        for k in range(8):
            if obj[i, k, 0] < 0.5:
                continue
            m = gc == int(obj[i, k, 1])
            if not m.any():
                continue
            d0.append(np.linalg.norm(gxy[m] - obj[i, k, 2:4], axis=1).min())
            d1.append(np.linalg.norm(gxy[m] - o2[k, 2:4], axis=1).min())
    d0, d1 = np.array(d0), np.array(d1)
    r = dict(n_frames_moving=nmov, n_obj=len(d0), lag_frames=lag, med_no_comp=float(np.median(d0)), med_comp=float(np.median(d1)),
             frac2_no_comp=float((d0 < 2).mean()), frac2_comp=float((d1 < 2).mean()))
    assert r["med_comp"] < r["med_no_comp"], r
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", default=os.path.join(G.ROOT, "results/ggs_b2d_20261201/teacher_geom_b2d.npz"))
    a = ap.parse_args()
    out = {}
    for name, fn in [("1_parse", t1_parse), ("2_synth_frame", t2_synth), ("3_compensate", t3_comp), ("4_frames", t4_frames),
                     ("5_npz_rows", lambda: t5_npz(a.geom)), ("6_comp_real_val", lambda: t6_comp_real(a.geom))]:
        out[name] = fn()
        print(name, out[name], flush=True)
    print(json.dumps(out, ensure_ascii=False), "\nTEST_GGS_B2D_OK", flush=True)


if __name__ == "__main__":
    main()
