# 신규(2026-12-02): B2D 교사 재선택 머리 — CPU 단위 시험(GPU·val 미사용). 실제 자료는 train 만 읽는다.
"""사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d_teacher_rerank/test_cpu.py"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
os.environ["RERANK_DEVICE"] = "cpu"
os.environ.setdefault("RERANK_W", tempfile.mkdtemp())
import common_b2d as C  # noqa: E402

OK = []


def ok(name):
    OK.append(name); print("ok", name, flush=True)


def t_teacher_tokens():
    rng = np.random.default_rng(0)
    h = {f: rng.normal(size=(C.LENS[f], 1536)) for f in C.FOLDERS}; m = {f: np.ones(C.LENS[f]) for f in C.FOLDERS}
    T = C.teacher_tokens(h, m)
    assert T.shape == (601, 1536) and C.NTOK == 601 and C.SEG[-1] == 601
    b = np.linspace(0, 1889, 65).astype(int)
    assert np.allclose(T[0], h["context"][b[0]:b[1]].mean(0), atol=1e-5)
    assert np.allclose(T[C.SEG[6]:], h["action"], atol=1e-5)
    m2 = dict(m); m2["plan"] = np.r_[0, np.ones(12)]
    try:
        C.teacher_tokens(h, m2); raise AssertionError("마스크 0 통과")
    except RuntimeError:
        pass
    # 온라인 분리 → 같은 결과
    qh = np.concatenate([h[f] for f in C.FOLDERS]); qm = np.concatenate([m[f] for f in C.FOLDERS])
    qt = np.concatenate([np.full(C.LENS[f], k) for k, f in enumerate(C.FOLDERS)])
    assert np.array_equal(C.teacher_tokens(*C.split_online(qh, qm, qt)), T)
    ok("teacher_tokens·online split")


def t_lane():
    # 직선 중심선 x = 0, y 0..40 (진행 +y)
    p = np.stack([np.zeros(41), np.arange(41.0)], 1)
    segs = np.stack([p[:-1], p[1:]], 1)
    d, u = C.lane_dist(np.array([[1.0, 5.0], [-3.0, 10.0]]), segs)
    assert np.allclose(d, [1.0, 3.0]) and np.allclose(u, [[0, 1], [0, 1]])
    g = np.stack([np.zeros(6), np.arange(1, 7) * 2.0], 1)                # GT 3 s 12 m 직진
    s = C.resample_spat2m(g); assert np.allclose(s[:, 1], [2, 4, 6, 8, 10, 12])
    modes = np.stack([np.stack([np.full(6, dx), np.arange(1, 7) * 2.0], 1) for dx in (0.0, 1.5, 3.0)])
    off, dm, valid = C.offroad_label(modes, g, segs)
    assert off.tolist() == [False, False, True] and valid.all()
    # GT 가 짧으면 GT 길이 밖 점은 라벨 제외
    off2, _, v2 = C.offroad_label(modes, g * 0.25, segs)
    assert v2.sum() == 1 and off2.tolist() == [False, False, True]
    rev = segs[:, ::-1]                                                  # 같은 선, 진행 방향 −y
    assert C.wrongway_diag(modes[:1], rev).tolist() == [True] and C.wrongway_diag(modes[:1], segs).tolist() == [False]
    ok("lane_dist·offroad_label·resample_spat2m")


def t_rescore_speed():
    """오프라인 rescore_speed_offline = 원 plan_decoder.rescore_speed + decode 의 속도 구간 선택(합성 자료, 배포 속성)"""
    import torch
    from projects.mmdet3d_plugin.models.head.motion_planning.plan_decoder import SparsePlanDecoder as SPD
    meta = dict(rescore_ego_offset=0.384, ego_size=[4.89, 1.84, 1.49], ego_start_yaw=float(np.pi / 2), ego_fut_ts=6, ego_fut_mode=48)
    pd = object.__new__(SPD)
    for k, v in meta.items():
        setattr(pd, k, v)
    pd.rescore_mode = "box"; pd.speed_refer = ("temp", "5hz")
    rng = np.random.default_rng(1)
    M, A, K = 48, 7, 6
    n_hit = 0
    for trial in range(20):
        sreg = np.cumsum(rng.normal([0, 1.0], [0.1, 0.6], size=(3, M, 6, 2)), 2).astype(np.float32) * rng.uniform(0, 3)
        scls = rng.normal(size=(3, M)).astype(np.float32)
        det = np.zeros((A, 11), np.float32); det[:, :2] = rng.uniform([-3, 0], [3, 12], size=(A, 2)); det[:, 3:6] = np.log([1.9, 4.5, 1.5])
        yaw = rng.uniform(-np.pi, np.pi, A); det[:, 6] = np.sin(yaw); det[:, 7] = np.cos(yaw)
        conf = rng.uniform(0.15, 1, A).astype(np.float32)
        mcls = rng.uniform(size=(A, K)).astype(np.float32); mreg = np.cumsum(rng.normal(size=(A, K, 12, 2)), 2).astype(np.float32) * 0.3
        ac, drv = C.rescore_speed_offline(meta, sreg, scls, det, conf, mcls, mreg)
        for m in rng.choice(M, 4, replace=False):
            sd = {"5hz": {"cls_preds": torch.as_tensor(scls[:, m])[:, None], "reg_preds": torch.as_tensor(sreg[:, m])}}
            det_out = {"classification": [torch.as_tensor(np.log(conf / (1 - conf + 1e-9)))[None, :, None]], "prediction": [torch.as_tensor(det)[None]]}
            mot_out = {"classification": [torch.as_tensor(np.log(mcls / (1 - mcls + 1e-9)))[None]], "prediction": [torch.as_tensor(np.diff(np.concatenate([np.zeros((A, K, 1, 2), np.float32), mreg], 2), axis=2))[None]]}
            o = SPD.rescore_speed(pd, sd, det_out, mot_out)["5hz"]
            want = o["reg_preds"][torch.argmax(o["cls_preds"])].numpy()
            assert np.allclose(drv[m], want, atol=1e-5), (trial, m, np.abs(drv[m] - want).max())
            n_hit += int(ac[m])
    ok(f"rescore_speed_offline = 원 rescore_speed (all_col 발생 {n_hit})")


def t_head():
    """B2D 구동기 = nuScenes 통과본 모듈 그대로(같은 구조·입력·라벨·선택 규칙). CPU 에서 구조·규칙만 확인(nuScenes Data 는 cuda 고정)."""
    import torch
    import head_b2d as H
    NH = H.NH
    assert NH.__file__.endswith(os.path.join("nusc_teacher_rerank", "head.py"))
    assert not any(hasattr(H, k) for k in ("build_model", "Data", "train_eval", "pick")), "B2D 구동기에 머리·학습·선택 정의가 따로 있으면 안 된다"
    rng = np.random.default_rng(0)
    M = 48
    m = NH.build_model("G", 33, C.SEG).eval()
    n_g = sum(p.numel() for p in m.parameters()); n_o = sum(p.numel() for p in NH.build_model("O", 33, C.SEG).parameters())
    x0 = torch.as_tensor(rng.normal(size=(4, M, 33)), dtype=torch.float32); q = torch.as_tensor(rng.normal(size=(4, M, 256)), dtype=torch.float32)
    T = torch.as_tensor(rng.normal(size=(8, 601, 256)), dtype=torch.float32)
    with torch.no_grad():
        a = m(x0, q, T[:4]); b = m(x0, q, T[4:8])
    assert all(torch.equal(u, v) for u, v in zip(a, b)) and a[0].shape == (4, M) and len(a) == 2       # 게이트 0 → 교사 무관, 출력 = L2·충돌 두 개
    scene = np.array([f"c{i // 10}" for i in range(300)])
    assert (scene[NH.shuffle_rows(scene, np.arange(300), seed=0)] != scene).all()
    # pick 규칙(nuScenes 그대로): 충돌 제약 안에서 L2 최소
    L2 = np.abs(rng.normal(size=(300, M, 6))); COL = (rng.uniform(size=(300, M, 6)) < 0.02).astype(np.float32)
    base = NH.metrics(L2, COL, rng.integers(0, M, 300))
    best, rows, feas = NH.pick({(1e-3, 6): (rng.normal(size=(300, M)), rng.uniform(size=(300, M)))}, L2, COL, base[1])
    assert len(rows) == len(NH.MUS) and set(best) == {"lr", "ep", "mu", "L2", "col"}
    # 판정 식 = nuScenes cmd_judge 그대로 사용(구동기 judge 는 해시 확인 뒤 NH.cmd_judge 호출)
    import inspect
    src = inspect.getsource(H.cmd_judge)
    assert "NH.cmd_judge()" in src and "prereg.sha256" in src
    print(f"  머리 파라미터 G {n_g / 1e6:.2f} M / O {n_o / 1e6:.2f} M", flush=True)
    ok("head: nuScenes 모듈 재사용·게이트 0 교사 무관·섞기·pick 규칙·판정 식 동일")


def t_real_train():
    """실제 train 자료(행동 머리 기록 train 샤드 첫 part 일부): 교사 캐시 601 토큰, GT 지도 차로 밖 비율(GT 공간 경로)"""
    import glob
    import json
    import pickle
    import torch
    from build_teacher_tokens_b2d import load_raw
    p = sorted(glob.glob(os.path.join(ROOT, "results/b2d_action_head_20261202/dump_train_k0/part_*.pt")))
    if not p:
        print("skip-real: 행동 머리 train 기록 없음"); return
    S = torch.load(p[0], map_location="cpu", weights_only=False)[:200:5]   # 신뢰 자료: 저장소 기록
    T = load_raw(S[0]["token"]); assert T.shape == (601, 1536) and np.isfinite(T).all()
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/b2d_infos_train.pkl"), "rb"))
    maps = pickle.load(open(os.path.join(ROOT, "data/infos/b2d_map_infos.pkl"), "rb"))
    from prep_rerank_b2d import info_token
    byt = {info_token(x): x for x in infos}
    gd, dd, offd = [], [], []
    for s in S:
        info = byt[s["token"]]                                           # dump idx 는 데이터셋 순서(split_group) 색인 → token 으로 찾는다
        w2l = np.asarray(info["sensors"]["LIDAR_TOP"]["world2lidar"], np.float64)
        segs = C.center_lanes(maps[info["town_name"]], w2l, np.linalg.inv(w2l)[0:2, 3])
        g = np.cumsum(s["gt"], 0).astype(np.float64)
        d0, _ = C.lane_dist(np.zeros((1, 2)), segs); dd.append(float(d0[0]))
        gs = C.resample_spat2m(g); v = ~np.isnan(gs[:, 0])
        if v.any():
            gd.append(float(C.lane_dist(gs[v], segs)[0].max()))
        off, _, _ = C.offroad_label(s["reg"]["spat_2m"].astype(np.float64), g, segs); offd.append(float(off.mean()))
    print(json.dumps(dict(n=len(S), ego_to_center_med=float(np.median(dd)), ego_to_center_p95=float(np.percentile(dd, 95)),
                          gt_path_max_dist_med=float(np.median(gd)) if gd else None, gt_path_offroad_frac=float(np.mean(np.array(gd) > C.D_OFF)) if gd else None,
                          mode_off_frac=float(np.mean(offd)))), flush=True)
    assert np.median(dd) < 1.0, "자차–중심선 거리 중앙값이 1 m 이상(좌표 변환 의심)"
    ok("실제 train: 교사 601 토큰·GT 지도 중심선 정합")


if __name__ == "__main__":
    t_teacher_tokens(); t_lane(); t_head(); t_rescore_speed(); t_real_train()
    print(f"전부 통과 {len(OK)}")
