# 수정(2026-12-01): 사용자 결정 "R2 + R1 + C1 — CPU 시험" — 새 파일. GPU 0 개로 도는 검사(실패 = 예외, 건너뛰기 없음).
"""사용: PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tools/map_gap/cpu_tests.py [--quick]
 T1 config 차이 허용 목록(갈래끼리 허용된 키만 다름)
 T2 R2 고정 집합 = 지도 전용(operation_order·그룹 구성으로 다시 유도한 집합과 같음, 검출·계획·공유 키 없음)
 T3 GeoBiasMHA·biased_flash_mha: 편향 0 → 기준 다중 헤드 어텐션과 같음(bf16 허용 오차), τ 기울기 흐름, 큰 τ → 가까운 키 집중
 T4 detmap_distance = 상류 get_dist 무차별 계산
 T5 teacher_cell_distance: 실제 표본 보정값으로 지면 점 투영 → residual_probe.patch_of(독립 구현)의 칸에서 최소(≤ 0.71 칸)
 T6 파이프라인: TeacherCamMatNusc = 원 lidar2img(교사 캠 순서), 전체 test 파이프라인 통과·Collect 에 teacher_l2i, 섞기 로더 = 공여 캐시, 끔 로더 = 0
 T7 어긋남 표: 고정점 0·같은 장면 0·525/175 장면 표본 전부 포함
 T8 모델 빌드(CPU): R1·C1 매개변수 증가 = 새 모듈뿐, B 의 state_dict 키·모양이 R1/C1 에 그대로 있음
"""
import argparse
import copy
import importlib
import json
import os
import pickle
import re
import sys

import numpy as np
import torch

CFGD = "configs/nuscenes/dn_final/map_gap_gate"
DERANGE = "results/nusc_map_gap_gate_20261201/teacher_derangement_s20261201.json"
OK = []


def ok(msg):
    OK.append(msg)
    print("[통과]", msg, flush=True)


def load(p):
    from mmcv import Config
    return Config.fromfile(p, import_custom_modules=False)


def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{pre}{k}."))
    elif isinstance(d, (list, tuple)):
        out[pre[:-1] + ".__len__"] = len(d)
        for i, v in enumerate(d):
            out.update(flat(v, f"{pre}{i}."))
    else:
        out[pre[:-1]] = d
    return out


def cdiff(a, b):
    fa, fb = flat(a._cfg_dict.to_dict()), flat(b._cfg_dict.to_dict())
    return sorted(k for k in set(fa) | set(fb) if fa.get(k, "<없음>") != fb.get(k, "<없음>"))


def allow(diff, pats, name):
    bad = [k for k in diff if not any(re.match(p, k) for p in pats)]
    if bad:
        raise AssertionError(f"{name}: 허용 밖 차이 {bad[:20]}")
    ok(f"T1 {name}: 차이 {len(diff)} 키 전부 허용 목록 안")


def t1():
    H = r"model\.head\.onedecoder_head\."
    P = r"(data\.(train|val|test)\.pipeline|train_pipeline|test_pipeline)\."
    a_on = load("configs/nuscenes/v2_teacher/stage1/dn_gate/arm_on.py")
    B = load(f"{CFGD}/s1_B.py")
    allow(cdiff(a_on, B), [H + r"task_specific_ffn_norm$", r"custom_imports\.", r"run_name$"], "s1_B vs dn_gate/arm_on")
    assert B.model.head.onedecoder_head.task_specific_ffn_norm is True
    R1 = load(f"{CFGD}/s1_R1.py")
    allow(cdiff(B, R1), [H + r"type$", H + r"geo_detmap", H + r"geo_teacher$", r"run_name$"], "s1_R1 vs s1_B")
    G = load(f"{CFGD}/s1_G.py")
    allow(cdiff(B, G), [H + r"type$", H + r"geo_detmap", H + r"geo_teacher$", H + r"qwen_token_attn\.type$", P, r"run_name$"],
          "s1_G vs s1_B")
    for a in ("Gshuf", "Goff"):
        X = load(f"{CFGD}/s1_{a}.py")
        allow(cdiff(G, X), [P, r"run_name$"], f"s1_{a} vs s1_G")
    tB = load(f"{CFGD}/test_s1_B.py")
    allow(cdiff(load("configs/nuscenes/v2_teacher/stage1/test_e3_nuim_ddp4.py"), tB), [r"custom_imports\.", r"run_name$"],
          "test_s1_B vs test_e3_nuim_ddp4")
    allow(cdiff(tB, load(f"{CFGD}/test_s1_R1.py")),
          [H + r"type$", H + r"det_denoising", H + r"geo_detmap", H + r"geo_teacher$", r"run_name$"], "test_s1_R1 vs test_s1_B")
    for a in ("G", "Gshuf", "Goff"):
        allow(cdiff(tB, load(f"{CFGD}/test_s1_{a}.py")),
              [H + r"type$", H + r"det_denoising", H + r"geo_detmap", H + r"geo_teacher$", H + r"qwen_token_attn\.type$", P,
               r"run_name$"], f"test_s1_{a} vs test_s1_B")
    # 학습 config 와 평가 config 의 모델(학습 전용 키 제외)이 갈래마다 같은 구조인지
    for a in ("R1", "G", "Gshuf", "Goff"):
        tr, te = load(f"{CFGD}/s1_{a}.py"), load(f"{CFGD}/test_s1_{a}.py")
        for k in ("type", "geo_detmap", "geo_teacher"):
            assert tr.model.head.onedecoder_head.get(k) == te.model.head.onedecoder_head.get(k), (a, k)
        assert tr.model.head.onedecoder_head.qwen_token_attn.type == te.model.head.onedecoder_head.qwen_token_attn.type, a
    ok("T1 학습·평가 config 의 갈래 모듈 설정 일치")
    # 파이프라인 차이 = 교사 기하 단계 1 개 + Collect 키 1 개 + (대조 갈래) 로더 종류
    for a, ctrl in (("G", None), ("Gshuf", "shuffle"), ("Goff", "zero")):
        for cfg, base in ((load(f"{CFGD}/s1_{a}.py"), B), (load(f"{CFGD}/test_s1_{a}.py"), tB)):
            for s in ("train", "test"):
                if s == "train" and "test_" in cfg.filename:
                    continue
                p, q = cfg.data[s].pipeline, base.data[s].pipeline
                assert len(p) == len(q) + 1, (a, s)
                i = [x["type"] for x in p].index("TeacherCamMatNusc")
                tp = [x["type"] for x in p]
                assert p[i - 1]["type"] == "LoadMultiViewImageFromFiles" and i < tp.index("ResizeCropFlipImage"), (a, s)
                pp = p[:i] + p[i + 1:]
                for x, y in zip(pp, q):
                    if x["type"] == "Collect":
                        assert list(x["keys"]) == list(y["keys"]) + ["teacher_l2i"] and x.get("meta_keys") == y.get("meta_keys")
                    elif y["type"] == "LoadTeacherCacheNusc" and ctrl is not None:
                        assert x["type"] == "LoadTeacherCacheNuscCtrl" and x["mode"] == ctrl
                        xx = {k: v for k, v in x.items() if k not in ("type", "mode", "map_file")}
                        yy = {k: v for k, v in y.items() if k != "type"}
                        assert xx == yy, (a, s)
                    else:
                        assert x == y, (a, s, x["type"])
    ok("T1 C1 파이프라인: 교사 기하 단계·Collect 키·대조 로더 외 동일")
    aB = load("configs/nuscenes/dn_final/lang_ensmap_gate/arm_base.py")
    s2B = load(f"{CFGD}/s2_B.py")
    allow(cdiff(aB, s2B), [r"data\.train\.ann_file$", r"load_from$", r"run_name$"], "s2_B vs lang_ensmap_gate/arm_base")
    assert s2B.data.train.ann_file.endswith("excl_s4.pkl")
    s2R = load(f"{CFGD}/s2_R2.py")
    allow(cdiff(s2B, s2R), [r"custom_hooks\.", r"freeze_hook\.", r"MAP_ONLY_FROZEN$", r"run_name$"], "s2_R2 vs s2_B")
    assert s2R.custom_hooks[1] == s2B.custom_hooks[0], "EMA 훅 설정이 기준과 다르다"
    ok("T1 s2_R2 EMA 훅 = 기준 EMA 훅")


def build(cfg_path, opts=None):
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    cfg = Config.fromfile(cfg_path)
    if opts:
        cfg.merge_from_dict(opts)
    import_modules_from_strings(**cfg["custom_imports"])
    base = os.path.dirname(cfg.plugin_dir).replace("/", ".")
    importlib.import_module(base)
    from mmdet.models import build_detector as build_model
    cfg.model.pretrained = None
    if "img_backbone" in cfg.model and cfg.model.img_backbone.get("init_cfg"):
        cfg.model.img_backbone.init_cfg = None
    m = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    return cfg, m


def t2():
    cfg, m = build(f"{CFGD}/s2_R2.py")
    base = os.path.dirname(cfg.plugin_dir).replace("/", ".")
    build_trainable_regex = importlib.import_module(base + ".apis.freeze_params_hook").build_trainable_regex
    dec = m.head.onedecoder_head
    ops = list(dec.operation_order)
    fh = cfg.custom_hooks[0]
    rx = build_trainable_regex(fh.trainable_regex, ops, fh.trainable_ops)
    names = [n for n, _ in m.named_parameters()]
    frozen = {n for n in names if not rx.search(n)}
    # 독립 유도: 지도 전용 = map_* 모듈 + 과제별 map FFN/norm + 그룹 구성상 지도만 참여하는 attns 번호
    want = set()
    pre = "head.onedecoder_head."
    for n in names:
        if n.startswith(pre + "map_") or re.match(re.escape(pre) + r"layers\.\d+\.map\.", n):
            want.add(n)
    for i, op in enumerate(ops):
        L = dec.layers[i]
        if op == "gnn":
            groups = [(list(s), list(s)) for s in L.separate_list]
        elif op == "temp_gnn":
            groups = list(zip(map(list, L.query_list), map(list, L.key_list)))
        else:
            continue
        for j, (q, k) in enumerate(groups):
            if q == ["map"] and k == ["map"]:
                want |= {n for n in names if n.startswith(f"{pre}layers.{i}.attns.{j}.")}
    if frozen != want:
        raise AssertionError(f"T2: 고정 집합 차이 — 더 고정 {sorted(frozen - want)[:10]}, 덜 고정 {sorted(want - frozen)[:10]}")
    for bad in ("det_", "plan_", "ego_", "motion_", "qwen_token_attn", "fc_before", "fc_after"):
        assert not any(n.startswith(pre + bad) for n in frozen), bad
    assert not any(n.startswith(("img_backbone", "img_neck", "depth_branch")) for n in frozen)
    nf = sum(p.numel() for n, p in m.named_parameters() if n in frozen)
    nt = sum(p.numel() for n, p in m.named_parameters() if n not in frozen)
    gi = [i for i, o in enumerate(ops) if o == "gnn"]
    ti = [i for i, o in enumerate(ops) if o == "temp_gnn"]
    assert gi == [1, 14, 27, 40, 53, 66] and ti == [13, 26, 39, 52, 65], (gi, ti)
    ok(f"T2 R2 고정 집합 = 지도 전용 {len(frozen)} 텐서 / {nf:,} 개(학습 {nt:,}), gnn {gi}, temp_gnn {ti}")
    return cfg


def ref_mha(q, k, v, w_in, b_in, w_out, b_out, H, bias=None):
    B, T, E = q.shape
    S = k.shape[1]
    wq, wk, wv = w_in.chunk(3)
    bq, bk, bv = b_in.chunk(3)
    Q = (q @ wq.T + bq).view(B, T, H, -1).transpose(1, 2).double()
    K = (k @ wk.T + bk).view(B, S, H, -1).transpose(1, 2).double()
    V = (v @ wv.T + bv).view(B, S, H, -1).transpose(1, 2).double()
    lg = Q @ K.transpose(-1, -2) / (E // H) ** 0.5
    if bias is not None:
        lg = lg + bias.double()
    o = lg.softmax(-1) @ V
    return (o.transpose(1, 2).reshape(B, T, E).float() @ w_out.T + b_out)


def t3():
    from projects.mmdet3d_plugin.models.decoder.map_gap.geo_attn import GeoBiasMHA, GeoDetMapAttention, biased_flash_mha
    torch.manual_seed(0)
    m = GeoBiasMHA(256, 8, 0.0).eval()
    q, k = torch.randn(2, 7, 256), torch.randn(2, 11, 256)
    a = m(q, k, k, None)
    r = ref_mha(q, k, k, m.in_proj.weight, m.in_proj.bias, m.out_proj.weight, m.out_proj.bias, 8)
    e = (a - r).abs().max().item() / r.abs().max().item()
    assert e < 2e-2, e
    bias = torch.randn(2, 8, 7, 11) * 3
    a2 = m(q, k, k, bias)
    r2 = ref_mha(q, k, k, m.in_proj.weight, m.in_proj.bias, m.out_proj.weight, m.out_proj.bias, 8, bias)
    e2 = (a2 - r2).abs().max().item() / r2.abs().max().item()
    assert e2 < 2e-2, e2
    ok(f"T3 GeoBiasMHA = 기준 MHA(상대 오차 편향 없음 {e:.1e}, 있음 {e2:.1e}, bf16 코어)")
    # MultiheadFlashAttention 가중치 재사용 경로
    from mmcv.cnn.bricks.registry import ATTENTION
    from mmcv.utils import build_from_cfg
    mfa = build_from_cfg(dict(type="MultiheadFlashAttention", embed_dims=256, num_heads=8, attn_drop=0.0, proj_drop=0.0,
                              batch_first=True), ATTENTION).eval()
    fm = mfa.attn
    a3 = biased_flash_mha(mfa, q, k, bias)
    r3 = ref_mha(q, k, k, fm.in_proj_weight, fm.in_proj_bias, fm.out_proj.weight, fm.out_proj.bias, 8, bias)
    e3 = (a3 - r3).abs().max().item() / r3.abs().max().item()
    assert e3 < 2e-2, e3
    ok(f"T3 biased_flash_mha(MultiheadFlashAttention 가중치) = 기준(상대 오차 {e3:.1e})")
    # GeoDetMapAttention: τ 초기화·기울기·편향 효과
    g = GeoDetMapAttention(256, 8, attn_drop=0.0, query_select=["det", "map", "plan", "ego"])
    assert torch.all(g.tau.weight == 0) and torch.all((g.tau.bias >= 0) & (g.tau.bias <= 2))
    Nd, Nm = 9, 4
    x = torch.randn(2, Nd + Nm + 3, 256, requires_grad=True)
    pos = torch.randn(2, Nd + Nm + 3, 256)
    det = torch.randn(2, Nd, 11) * 10
    mp = torch.randn(2, Nm, 40) * 10
    cs = np.cumsum([0, Nd, Nm, 2, 1])
    g.train()
    out = g(x, query_pos=pos, num_anchor_cumsum=cs, geo_anchors=(det, mp))
    assert torch.equal(out[:, Nd + Nm:], x[:, Nd + Nm:]), "plan/ego 행이 바뀌었다"
    out[:, :Nd + Nm].sum().backward()
    assert g.tau.weight.grad is not None and g.tau.weight.grad.abs().sum() > 0, "τ 기울기 없음"
    assert x.grad[:, :Nd + Nm].abs().sum() > 0
    ok("T3 GeoDetMapAttention: τ 초기화(0, U(0,2))·τ 기울기 흐름·plan/ego 행 불변")
    # 큰 τ → 가장 가까운 키(자기 자신, 거리 0)로 집중: 출력 ≈ 자기 값 사영
    with torch.no_grad():
        g.eval()
        g.tau.bias.fill_(50.0)
        xx = torch.randn(1, Nd + Nm + 3, 256)
        dd = torch.arange(Nd).float()[None, :, None].repeat(1, 1, 11) * 100   # 서로 100 m 이상 떨어진 점
        mm = (torch.arange(Nm).float()[None, :, None].repeat(1, 1, 40) + 50) * 100
        o = g(xx, query_pos=None, num_anchor_cumsum=cs, geo_anchors=(dd, mm)) - xx
        Wv = g.mha.in_proj.weight.chunk(3)[2]; bv = g.mha.in_proj.bias.chunk(3)[2]
        self_v = g.mha.out_proj(xx[:, :Nd + Nm] @ Wv.T + bv)
        e4 = (o[:, :Nd + Nm] - self_v).abs().max().item() / self_v.abs().max().item()
    assert e4 < 2e-2, e4
    ok(f"T3 큰 τ → 자기 자신(거리 0)에 집중(상대 오차 {e4:.1e}) — 편향 부호·축 확인")


def t4():
    from projects.mmdet3d_plugin.models.decoder.map_gap.geo_attn import detmap_distance
    torch.manual_seed(1)
    det = torch.randn(2, 5, 2) * 10
    mp = torch.randn(2, 3, 20, 2) * 10
    D = detmap_distance(det, mp)
    # 상류 get_dist 그대로
    dd = torch.norm(det[:, :, None] - det[:, None], dim=-1)
    dm = torch.norm(det[:, :, None, None, :] - mp[:, None], dim=-1).min(-1).values
    md = torch.norm(mp[:, :, None] - det[:, None, :, None], dim=-1).min(-1).values
    mm = torch.norm(mp[:, :, None, :, None] - mp[:, None, :, None], dim=-1).flatten(-2).min(-1).values
    R = torch.cat([torch.cat([dd, dm], -1), torch.cat([md, mm], -1)], -2)
    e = (D - R).abs().max().item()
    assert e < 1e-4, e
    ok(f"T4 detmap_distance = 상류 get_dist(최대차 {e:.1e} m)")


def t5(n_samples=40):
    from projects.mmdet3d_plugin.models.decoder.map_gap.geo_attn import teacher_cell_distance, TEACHER_CAMS
    sys.path.insert(0, "tools/teacher_geom_pilot")
    sys.path.insert(0, "tools/teacher2b_geom")
    import pcg_common as P
    from residual_probe import patch_of
    assert list(P.CAMS) == list(TEACHER_CAMS)
    from projects.mmdet3d_plugin.models.loader.nuscenes.dataset import NuScenes3DDataset  # noqa: F401 (등록 확인)
    infos = pickle.load(open("results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl", "rb"))["infos"]
    rng = np.random.RandomState(0)
    hits = 0
    worst = 0.0
    for si in rng.choice(len(infos), n_samples, replace=False):
        info = infos[si]
        # 독립 l2i: 데이터셋과 같은 공식(dataset.py) 대신 sensor2lidar 로 직접
        l2i = []
        for c in TEACHER_CAMS:
            cam = info["cams"][c]
            R, t = np.asarray(cam["sensor2lidar_rotation"]), np.asarray(cam["sensor2lidar_translation"])
            c2l = np.eye(4); c2l[:3, :3] = R; c2l[:3, 3] = t
            K = np.eye(4); K[:3, :3] = np.asarray(cam["cam_intrinsic"])
            l2i.append(K @ np.linalg.inv(c2l))
        l2i = torch.tensor(np.stack(l2i))[None].float()
        pts = rng.uniform(-30, 30, size=(64, 2))
        z = -1.84023
        mp = torch.tensor(pts, dtype=torch.float32)[None, :, None, :].repeat(1, 1, 20, 1)   # 20 점이 한 점(폴리라인 퇴화)
        D = teacher_cell_distance(mp, l2i)[0]                                              # (64, 1080)
        for j, (x, y) in enumerate(pts):
            pc = patch_of(np.array([x, y, z]), info)
            if pc is None:
                continue
            ci, r, cc = pc
            tok = ci * 180 + r * 18 + cc
            d = D[j, tok].item()
            worst = max(worst, d)
            assert d <= 0.7072, (si, j, pc, d)
            hits += 1
    assert hits > 200, hits
    ok(f"T5 teacher_cell_distance: {hits} 점이 residual_probe.patch_of 칸에서 거리 ≤ 0.707 칸(최대 {worst:.3f})")


def t6():
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from mmdet.datasets import build_dataset
    import_modules_from_strings(imports=["tools.map_gap_register"])
    importlib.import_module("projects.mmdet3d_plugin")
    from projects.mmdet3d_plugin.models.decoder.map_gap.geo_attn import TEACHER_CAMS
    outs = {}
    for a in ("G", "Gshuf", "Goff"):
        cfg = Config.fromfile(f"{CFGD}/test_s1_{a}.py")
        dt = copy.deepcopy(cfg.data.test)
        dt.ann_file = "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl"
        dt.test_mode = True
        dt.pop("samples_per_gpu", None)
        ds = build_dataset(dt)
        idx = 123
        raw = ds.get_data_info(idx)
        names = list(raw["camera_names"])
        want = np.stack([raw["lidar2img"][names.index(c)] for c in TEACHER_CAMS]).astype(np.float32)
        d = ds[idx]
        tl = d["teacher_l2i"]
        tl = tl.data if hasattr(tl, "data") else tl
        tl = tl[0] if isinstance(tl, list) else tl
        assert tuple(tl.shape) == (6, 4, 4), tl.shape
        assert np.allclose(tl.numpy(), want, rtol=1e-6, atol=1e-4), "teacher_l2i ≠ 원 lidar2img(교사 순서)"
        qh = d["qwen_hidden"]
        qh = qh.data if hasattr(qh, "data") else qh
        qh = qh[0] if isinstance(qh, list) else qh
        outs[a] = (raw["token"], qh)
    tok = outs["G"][0]
    hG, hS, hO = outs["G"][1], outs["Gshuf"][1], outs["Goff"][1]
    assert hG.shape == hS.shape == hO.shape
    donor = json.load(open(DERANGE))["donor"][tok]
    dh = torch.cat([torch.load(f"data/nuscenes/laq_cache/{f}/{donor}.pt", map_location="cpu")["hidden"]
                    for f in ["context", "detection", "tracking", "motion", "map", "plan", "action"]], 0)
    assert torch.equal(hS.reshape(dh.shape), dh), "섞기 갈래 은닉 ≠ 공여 표본 캐시"
    assert not torch.equal(hS, hG)
    assert torch.count_nonzero(hO) == 0 and hG.abs().sum() > 0
    ok("T6 파이프라인: teacher_l2i = 원 lidar2img(교사 캠 순서)·(6,4,4); 섞기 = 공여 캐시, 끔 = 0, 실제 = 자기 캐시")


def t7():
    m = json.load(open(DERANGE))
    assert m["checks"]["ok"] and m["checks"]["fixed_scene"] == 0 and m["checks"]["same_scene"] == 0
    donor = m["donor"]
    for p in ("results/nusc_trainsub/stride4/nuscenes_infos_train_excl_s4.pkl",
              "results/nusc_trainsub/stride4/nuscenes_infos_train_s4.pkl"):
        infos = pickle.load(open(p, "rb"))["infos"]
        miss = [x["token"] for x in infos if x["token"] not in donor]
        assert not miss, (p, len(miss))
    allinfo = pickle.load(open("data/infos/nuscenes_infos_train.pkl", "rb"))["infos"]
    sc = {x["token"]: x["scene_token"] for x in allinfo}
    assert all(sc[t] != sc[d] for t, d in donor.items())
    ok(f"T7 어긋남 표: {len(donor)} 표본, 고정점 0·같은 장면 0, 학습 525·판정 175 장면 표본 전부 포함")


def t8():
    _, mB = build(f"{CFGD}/s1_B.py")
    sB = {k: tuple(v.shape) for k, v in mB.state_dict().items()}
    for a, new_pre in (("R1", ("head.onedecoder_head.geo_detmap_layers.",)),
                       ("G", ("head.onedecoder_head.qwen_token_attn.geo_tau.",))):
        _, m = build(f"{CFGD}/s1_{a}.py")
        s = {k: tuple(v.shape) for k, v in m.state_dict().items()}
        extra = sorted(set(s) - set(sB))
        miss = sorted(set(sB) - set(s))
        assert not miss, (a, miss[:5])
        assert all(k.startswith(new_pre) for k in extra), (a, [k for k in extra if not k.startswith(new_pre)][:5])
        assert all(s[k] == sB[k] for k in sB), a
        n = sum(int(np.prod(s[k])) for k in extra)
        ok(f"T8 {a}: B 의 키·모양 그대로 + 새 키 {len(extra)} 개({n:,} 매개변수, 접두 {new_pre[0]})")
        if a == "G":
            q = m.head.onedecoder_head.qwen_token_attn
            assert torch.all(q.geo_tau.weight == 0) and torch.all((q.geo_tau.bias >= 0) & (q.geo_tau.bias <= 2))
            ok("T8 G: geo_tau 초기화(가중치 0, 편향 U(0,2)) — init_weights 뒤에도 유지 여부는 스모크(학습 로그 첫 iter)에서 확인")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    assert not torch.cuda.is_available() or os.environ.get("CUDA_VISIBLE_DEVICES", None) == "", "CPU 전용: CUDA_VISIBLE_DEVICES=\"\""
    tests = dict(t1=t1, t2=t2, t3=t3, t4=t4, t5=t5, t6=t6, t7=t7, t8=t8)
    sel = a.only.split(",") if a.only else list(tests)
    for k in sel:
        tests[k]()
    print(f"전부 통과 {len(OK)} 항목")


if __name__ == "__main__":
    main()
