# 수정(2026-11-17): 사용자 지시 "언어 토큰이 LiDAR와 Radar 3D 정보를 생성하게 해야 한다" — 가상 센서 CPU 단위 시험(GPU·학습 없음).
#   사용(저장소 루트): OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tools/verify_v2/test_pseudo_sensor_cpu.py
#   (1) 정답 compute_bev_targets: 칸 번호(행 우선 iy*48+ix, 격자 끝·밖), 물체 높이 임계, zmax/zmean, 레이더 평균 속도, 빈 입력.
#   (2) 정답 로더: _meta 불일치·파일 누락이면 즉시 실패, 정상 파일은 (7,48,48) float32 DC.
#   (3) 생성기(변형 B): 출력 형상, 카메라 입력을 주면 실패(언어만), 언어 → 예측 기울기, 초기 손실 크기·유한(빈 정답 포함),
#       detach_language 면 언어로 기울기 없음, 언어 마스크(패딩) 존중.
#   (4) 변형 C: 카메라 토큰 형상, 화소 광선 방위(전방 카메라 화면 중앙 → +x), 카메라 → 예측 기울기.
#   (5) K/V 합성: augment / replace / 평가 절제(pseudo·language), 학습 중 절제 금지.
#   (6) PseudoSensorTokenAttn: project_language == QwenTokenAttn.project_kv(같은 가중치), project_kv 항등·1536 입력 거부,
#       게이트 0 이면 출력 = 쿼리(비트 동일), 게이트 ≠0 이면 가상 센서 토큰까지 기울기.
#   (7) 지표: 완전 예측 → IoU 1·오차 0, 손으로 만든 첫 물체 거리.
#   (8) config: LaQ-AD 최종 config 와의 차이가 허용 목록뿐인지(1단계·2단계·SFT), 평가 파이프라인 동일, 학습 파이프라인 = LaQ-AD + 정답 읽기 1 단계.
#   (9) 전체 검출기 빌드(1단계 config): state_dict = LaQ-AD 키 + pseudo_sensor.* 뿐(LaQ-AD 체크포인트 키 호환).
import os
import sys
import tempfile

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

_orig_load = torch.load
def _load(*a, **kw):  # noqa: E302
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)
torch.load = _load  # noqa: E305

import projects.mmdet3d_plugin  # noqa: F401,E402
import tools.pseudo_sensor_register  # noqa: F401,E402
import torch.nn.functional as F  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.cnn.bricks.registry import ATTENTION  # noqa: E402
from mmcv.utils import build_from_cfg  # noqa: E402
from mmdet.models import build_backbone, build_detector  # noqa: E402

from projects.mmdet3d_plugin.models.decoder.temporal_self_attn import flash_attention as fa  # noqa: E402
from projects.mmdet3d_plugin.models.decoder.language_fusion.qwen_token_attn import QwenTokenAttn  # noqa: E402
from projects.mmdet3d_plugin.models.pseudo_sensor import (  # noqa: E402
    compute_bev_targets, LoadPseudoSensorBEVTargets, PseudoSensorMetric, TARGET_CHANNELS)
from projects.mmdet3d_plugin.models.pseudo_sensor.generator import PseudoSensorBEVGenerator  # noqa: E402

FAIL = []
C1 = "configs/nuscenes/pseudo_sensor/e3_nuim/stage1/train.py"
C2 = "configs/nuscenes/pseudo_sensor/e3_nuim/stage2/train.py"
C3 = "configs/nuscenes/pseudo_sensor/e3_nuim/mcmc_sft/sft_mcmc.py"
B1 = "configs/nuscenes/v2_teacher/stage1/train_e3_nuim_ddp4.py"
B2 = "configs/nuscenes/v2_teacher/stage2/train_e3_nuim.py"
B3 = "configs/nuscenes/v2_teacher/stage2/mcmc_sft/sft_mcmc.py"
L1 = "configs/nuscenes/token_lidar/e3_nuim/stage1/train.py"


def check(name, cond, detail=""):
    print(f"  [{'OK' if cond else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}", flush=True)
    if not cond:
        FAIL.append(name)


def flash_ref_forward(self, q, kv, causal=False, key_padding_mask=None):
    k, v = kv.unbind(2)
    q_, k_, v_ = (x.transpose(1, 2).float() for x in (q, k, v))
    mask = None if key_padding_mask is None else key_padding_mask[:, None, None, :].bool()
    out = F.scaled_dot_product_attention(q_, k_, v_, attn_mask=mask, dropout_p=0.0, scale=self.softmax_scale)
    return out.transpose(1, 2).to(q.dtype), None


fa.FlashAttention.forward = flash_ref_forward


def gen(**kw):
    torch.manual_seed(0)
    return PseudoSensorBEVGenerator(**kw)


# ---------------- (1) ----------------
def test_targets():
    print("(1) compute_bev_targets", flush=True)
    cs = 102.4 / 48
    lid = np.array([
        [-51.2 + 0.5 * cs, -51.2 + 0.5 * cs, -1.8, 0, 0],    # 칸 (0,0) 지면 점
        [-51.2 + 0.5 * cs, -51.2 + 0.5 * cs, -1.0, 0, 0],    # 칸 (0,0) 물체 점
        [-51.2 + 1.5 * cs, -51.2 + 0.5 * cs, -1.8, 0, 0],    # 칸 (iy 0, ix 1) 지면만
        [51.2 - 1e-4, 51.2 - 1e-4, 0.5, 0, 0],                # 마지막 칸
        [51.2, 0.0, 0.0, 0, 0],                               # 격자 밖(반열린 구간)
    ], np.float32)
    rad = np.array([
        [10.0, 0.0, 0.5, 5, 2.0, 0.0, 0.1],
        [10.5, 0.5, 0.5, 5, 4.0, 1.0, 0.2],
        [-30.0, 20.0, 0.5, 5, -1.0, -1.0, 0.0],
    ], np.float32)
    t = compute_bev_targets(lid, rad)
    check("형상 (7,48,48) float32", t.shape == (7, 48, 48) and t.dtype == np.float32)
    check("칸 (0,0): any 1·obj 1·zmax -1.0·zmean -1.4", t[0, 0, 0] == 1 and t[1, 0, 0] == 1 and abs(t[2, 0, 0] + 1.0) < 1e-6
          and abs(t[3, 0, 0] + 1.4) < 1e-6, f"{t[:4, 0, 0]}")
    check("칸 (iy0, ix1): any 1·obj 0 (z=-1.8 < -1.4)", t[0, 0, 1] == 1 and t[1, 0, 1] == 0)
    check("마지막 칸 (47,47) 점유, 격자 밖 점 무시", t[0, 47, 47] == 1 and t[0].sum() == 3, f"합 {t[0].sum()}")
    iy, ix = int((0.0 + 51.2) // cs), int((10.0 + 51.2) // cs)
    check("레이더 같은 칸 두 점 평균 속도 (3, 0.5)", t[4, iy, ix] == 1 and abs(t[5, iy, ix] - 3.0) < 1e-6 and abs(t[6, iy, ix] - 0.5) < 1e-6,
          f"{t[4:, iy, ix]}")
    check("레이더 점유 칸 수 2", t[4].sum() == 2)
    e = compute_bev_targets(np.zeros((0, 5), np.float32), np.zeros((0, 7), np.float32))
    check("빈 입력 → 전부 0", float(np.abs(e).sum()) == 0)


# ---------------- (2) ----------------
def test_loader():
    print("(2) LoadPseudoSensorBEVTargets", flush=True)
    import json
    with tempfile.TemporaryDirectory() as d:
        try:
            LoadPseudoSensorBEVTargets(d)({"token": "a"})
            check("_meta 없음 → 실패", False)
        except FileNotFoundError:
            check("_meta 없음 → 실패", True)
        json.dump(dict(channels=list(TARGET_CHANNELS), bev_range=[-51.2, -51.2, 51.2, 51.2], grid=[48, 48], obj_z_min=-1.0),
                  open(os.path.join(d, "_meta.json"), "w"))
        try:
            LoadPseudoSensorBEVTargets(d)({"token": "a"})
            check("_meta 의 obj_z_min 불일치 → 실패", False)
        except ValueError:
            check("_meta 의 obj_z_min 불일치 → 실패", True)
        json.dump(dict(channels=list(TARGET_CHANNELS), bev_range=[-51.2, -51.2, 51.2, 51.2], grid=[48, 48], obj_z_min=-1.4),
                  open(os.path.join(d, "_meta.json"), "w"))
        ld = LoadPseudoSensorBEVTargets(d)
        try:
            ld({"token": "missing"})
            check("파일 누락 → 실패", False)
        except FileNotFoundError:
            check("파일 누락 → 실패", True)
        np.save(os.path.join(d, "a.npy"), np.ones((7, 48, 48), np.float16))
        r = ld({"token": "a"})["pseudo_sensor_target"]
        check("정상 → DC (7,48,48) float32 stack", r.stack and r.data.shape == (7, 48, 48) and r.data.dtype == torch.float32)


# ---------------- (3) ----------------
def test_generator_b():
    print("(3) 생성기 변형 B", flush=True)
    g = gen()
    B, L = 2, 300
    lang = torch.randn(B, L, 256, requires_grad=True)
    out = g(lang, torch.ones(B, L, dtype=torch.uint8))
    check("tokens (2,2304,256) / lidar (2,4,48,48) / radar (2,3,48,48)",
          tuple(out["tokens"].shape) == (B, 2304, 256) and tuple(out["lidar"].shape) == (B, 4, 48, 48)
          and tuple(out["radar"].shape) == (B, 3, 48, 48))
    try:
        g(lang, None, torch.randn(B, 10, 256))
        check("변형 B 에 카메라 입력 → 실패", False)
    except ValueError:
        check("변형 B 에 카메라 입력 → 실패", True)
    tgt = torch.from_numpy(np.stack([compute_bev_targets(
        np.random.RandomState(s).uniform([-50, -50, -3, 0, 0], [50, 50, 2, 1, 0], (5000, 5)).astype(np.float32),
        np.random.RandomState(s + 9).uniform([-50, -50, 0, 0, -5, -5, 0], [50, 50, 1, 1, 5, 5, 0], (200, 7)).astype(np.float32))
        for s in range(B)]))
    losses = g.loss(out, tgt)
    tot = sum(losses.values())
    check("손실 4 개 유한, 키에 'loss'", len(losses) == 4 and all(torch.isfinite(v) and "loss" in k for k, v in losses.items()),
          ", ".join(f"{k}={float(v):.3f}" for k, v in losses.items()))
    check("초기 손실 합이 작다(< 5; LaQ-AD 1단계 초기 합 ~35)", float(tot) < 5, f"{float(tot):.3f}")
    tot.backward()
    check("언어 토큰까지 기울기", lang.grad is not None and float(lang.grad.abs().sum()) > 0)
    empty = g.loss(g(torch.randn(B, L, 256)), torch.zeros(B, 7, 48, 48))
    check("빈 정답(점 없음) → 손실 유한", all(torch.isfinite(v) for v in empty.values()),
          ", ".join(f"{k}={float(v):.4f}" for k, v in empty.items()))
    gd = gen(detach_language=True)
    lang2 = torch.randn(B, L, 256, requires_grad=True)
    s = sum(gd.loss(gd(lang2), tgt).values())
    check("detach_language → 언어로 기울기 없음", not s.requires_grad or (s.backward() or lang2.grad is None))
    # 패딩 마스크: 가린 토큰 값을 바꿔도 출력 불변
    m = torch.ones(B, L, dtype=torch.uint8); m[:, -50:] = 0
    g.eval()
    a1 = g(lang.detach(), m)["lidar"]
    lang3 = lang.detach().clone(); lang3[:, -50:] = 1e3
    a2 = g(lang3, m)["lidar"]
    check("패딩 토큰은 읽지 않는다", torch.allclose(a1, a2, atol=1e-5), f"최대 차 {float((a1 - a2).abs().max()):.2e}")


# ---------------- (4) ----------------
def test_generator_c():
    print("(4) 생성기 변형 C(카메라)", flush=True)
    g = gen(use_camera=True)
    B, N, h, w = 1, 6, 8, 22
    # 전방 카메라(광축 +x): lidar→cam R(x_cam = -y_l, y_cam = -z_l, z_cam = x_l), K(f=500, c=(352,128))
    K = torch.tensor([[500., 0, 352, 0], [0, 500., 128, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    R = torch.tensor([[0., -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]])
    P = (K @ R)[None, None].expand(B, N, 4, 4).clone()
    wh = torch.tensor([704., 256.]).expand(B, N, 2)
    feat = torch.randn(B, N, 256, h, w, requires_grad=True)
    tok = g.camera_tokens(feat, P, wh)
    check("카메라 토큰 (1, 6·8·22=1056, 256)", tuple(tok.shape) == (B, N * h * w, 256))
    # 화면 중앙 근처 화소 광선의 수평 방향 ≈ +x
    Pinv = torch.linalg.inv(P[0, 0].double())
    d = Pinv @ torch.tensor([352. * 10, 128. * 10, 10, 1]).double() - Pinv @ torch.tensor([352., 128., 1, 1]).double()
    check("광선 방위 기준: 화면 중앙 → +x", d[0] > 0 and abs(d[1]) < 1e-6, f"{d[:3].tolist()}")
    out = g(torch.randn(B, 50, 256), None, tok)
    sum(g.loss(out, torch.zeros(B, 7, 48, 48)).values()).backward()
    check("카메라 특징까지 기울기", feat.grad is not None and float(feat.grad.abs().sum()) > 0)
    try:
        g(torch.randn(B, 50, 256), None, None)
        check("변형 C 에 카메라 없음 → 실패", False)
    except ValueError:
        check("변형 C 에 카메라 없음 → 실패", True)


# ---------------- (5) ----------------
def test_compose():
    print("(5) K/V 합성", flush=True)
    B, L = 2, 30
    lang = torch.randn(B, L, 256)
    lm = torch.ones(B, L, dtype=torch.uint8)
    lt = torch.randint(0, 7, (B, L))
    tok = torch.randn(B, 2304, 256)
    g = gen()
    kv, m, t = g.compose_kv(lang, lm, lt, tok)
    check("augment: (B, L+2304), 앞은 언어 그대로, 유형 7", kv.shape == (B, L + 2304, 256) and torch.equal(kv[:, :L], lang)
          and torch.equal(t[:, :L], lt) and bool((t[:, L:] == 7).all()) and bool((m == 1).all()))
    kv, m, t = gen(kv_mode="replace").compose_kv(lang, lm, lt, tok)
    check("replace: (B, 2304)", kv.shape == (B, 2304, 256) and bool((t == 7).all()))
    g.eval()
    g.eval_kv_drop = "pseudo"
    kv, _, _ = g.compose_kv(lang, lm, lt, tok)
    check("평가 절제 pseudo → 언어만", torch.equal(kv, lang))
    g.eval_kv_drop = "language"
    kv, _, _ = g.compose_kv(lang, lm, lt, tok)
    check("평가 절제 language → 가상 센서만", kv.shape == (B, 2304, 256))
    g.train()
    try:
        g.compose_kv(lang, lm, lt, tok)
        check("학습 중 절제 → 실패", False)
    except RuntimeError:
        check("학습 중 절제 → 실패", True)


# ---------------- (6) ----------------
def test_attn():
    print("(6) PseudoSensorTokenAttn", flush=True)
    kw = dict(embed_dims=256, num_heads=8, qwen_hidden_dim=1536, gate_init=0.0, num_layers=6, seg_bounds=[900, 1000],
              proj_hidden=512, num_token_types=7, token_type_names=["context", "detection", "tracking", "motion", "map", "plan", "action"],
              route_segs=None)
    torch.manual_seed(1)
    a = build_from_cfg(dict(type="PseudoSensorTokenAttn", **kw), ATTENTION)
    torch.manual_seed(1)
    q0 = build_from_cfg(dict(type="QwenTokenAttn", **kw), ATTENTION)
    check("state_dict 키 = QwenTokenAttn 키", list(a.state_dict()) == list(q0.state_dict()))
    q0.load_state_dict(a.state_dict())
    with torch.no_grad():
        a.token_type_embed.normal_(); q0.token_type_embed.copy_(a.token_type_embed)
    B, L = 2, 40
    qh = torch.randn(B, L, 1536).to(torch.bfloat16)
    qt = torch.randint(0, 7, (B, L))
    k1, _ = a.project_language(qh, qt, torch.float32)
    k2, _ = q0.project_kv(qh, qt, torch.float32)
    check("project_language == QwenTokenAttn.project_kv", torch.equal(k1, k2))
    try:
        a.project_kv(qh, qt, torch.float32)
        check("1536 원본 입력을 디코더에 넘기면 실패", False)
    except RuntimeError:
        check("1536 원본 입력을 디코더에 넘기면 실패", True)
    g = gen()
    tok = torch.randn(B, 2304, 256, requires_grad=True)
    kv, m, t = g.compose_kv(k1, torch.ones(B, L, dtype=torch.uint8), qt, tok)
    kv2, _ = a.project_kv(kv, t, torch.float32)
    check("project_kv 항등", torch.equal(kv2, kv))
    a.eval()
    query = torch.randn(B, 1100, 256)
    out = a(query, kv, m, layer_idx=0, qwen_type=t, kv=kv2)
    check("게이트 0 → 출력 = 쿼리(비트 동일)", torch.equal(out, query))
    with torch.no_grad():
        a.gate.fill_(0.1)
    out = a(query, kv, m, layer_idx=0, qwen_type=t, kv=kv2)
    out.sum().backward()
    check("게이트 ≠0 → 가상 센서 토큰까지 기울기", tok.grad is not None and float(tok.grad.abs().sum()) > 0)
    try:
        build_from_cfg(dict(type="PseudoSensorTokenAttn", **dict(kw, route_segs=[["context"], ["map"], ["plan"]])), ATTENTION)
        check("route_segs 거부", False)
    except ValueError:
        check("route_segs 거부", True)


# ---------------- (7) ----------------
def test_metrics():
    print("(7) 지표", flush=True)
    g = gen()
    cc = g.cell_centers_metric()
    t = torch.from_numpy(np.stack([compute_bev_targets(
        np.random.RandomState(s).uniform([-50, -50, -3, 0, 0], [50, 50, 2, 1, 0], (3000, 5)).astype(np.float32),
        np.random.RandomState(s + 5).uniform([-50, -50, 0, 0, -5, -5, 0], [50, 50, 1, 1, 5, 5, 0], (100, 7)).astype(np.float32))
        for s in range(3)]))
    m = PseudoSensorMetric(cc)
    m.update(t, t)
    r = m.compute()
    check("완전 예측 → IoU 1, 오차 0, 일치율 1",
          r["iou_lidar_any"] == 1 and r["iou_radar_occ"] == 1 and r["mae_lidar_zmax_m"] == 0 and r["epe_radar_vel_mps"] == 0
          and r["mae_first_hit_range_m"] == 0 and r["first_hit_presence_agree"] == 1, f"{r}")
    # AUROC: 히스토그램 값 = 정확한 순위 AUROC(sklearn 식 직접 계산과 비교, 1/1000 구간 오차 이내)
    gtorch = torch.Generator().manual_seed(0)
    pr = torch.rand(2, 7, 48, 48, generator=gtorch)
    tg = (torch.rand(2, 7, 48, 48, generator=gtorch) < pr).float()
    m = PseudoSensorMetric(cc); m.update(pr, tg)
    x, y = pr[:, 0].flatten().double(), tg[:, 0].flatten()
    pos, neg = x[y > 0.5], x[y < 0.5]
    exact = float(((pos[:, None] > neg[None]).double().mean() + 0.5 * (pos[:, None] == neg[None]).double().mean()))
    check("AUROC(히스토그램) ≈ 정확한 순위 AUROC", abs(m.compute()["auroc_lidar_any"] - exact) < 2e-3,
          f"{m.compute()['auroc_lidar_any']:.4f} vs {exact:.4f}")
    # 첫 물체 거리: 정답은 +x 방향 20 m 칸, 예측은 30 m 칸 → 그 방위 오차 ≈ 10 m (칸 중심 기준)
    tt = torch.zeros(1, 7, 48, 48); pp = torch.zeros(1, 7, 48, 48)
    cs = 102.4 / 48
    iy = int(51.2 // cs)
    tt[0, 1, iy, int((20 + 51.2) // cs)] = 1
    pp[0, 1, iy, int((30 + 51.2) // cs)] = 1
    m = PseudoSensorMetric(cc)
    m.update(pp, tt)
    r = m.compute()
    exp = float(cc[iy * 48 + int((30 + 51.2) // cs)].norm() - cc[iy * 48 + int((20 + 51.2) // cs)].norm())
    check("첫 물체 거리 오차(손 계산)", abs(r["mae_first_hit_range_m"] - exp) < 1e-6, f"{r['mae_first_hit_range_m']:.3f} vs {exp:.3f}")


# ---------------- (8) ----------------
def _flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{p}.{k}" if p else k))
    else:
        out[p] = d
    return out


def test_configs():
    print("(8) config 대비", flush=True)
    # mmcv 가 실제로 읽는 최상위 키만 비교한다(config 안의 보조 변수 — teacher_loader·pseudo_sensor 등 — 는 제외).
    real = ("model", "data", "optimizer", "optimizer_config", "lr_config", "runner", "custom_hooks", "checkpoint_config",
            "evaluation", "load_from", "custom_imports", "fp16", "run_name", "log_config", "num_iters_per_epoch",
            "backbone_cp_non_reentrant", "seed_rank_offset", "dist_params", "workflow", "resume_from")
    common = {"custom_imports.imports", "custom_imports.allow_failed_imports", "data.train.pipeline", "load_from", "model.distill",
              "model.type", "model.head.onedecoder_head.qwen_token_attn.type", "run_name"}
    a1_extra = {"cumulative_iters", "num_gpus", "checkpoint_config.interval", "evaluation.interval", "runner.max_iters",
                "optimizer_config.cumulative_iters", "lr_config.warmup_iters", "custom_hooks", "num_iters_per_epoch",
                "data.num_stream_groups", "model.head.onedecoder_head.num_stream_groups"}
    for mine, base, allowed in ((C1, B1, common | a1_extra), (C2, B2, common), (C3, B3, common | {"data.train.plan_sft_target_file"})):
        a, b = Config.fromfile(mine), Config.fromfile(base)
        fa_, fb = _flat(a._cfg_dict.to_dict()), _flat(b._cfg_dict.to_dict())
        diff = sorted(k for k in set(fa_) | set(fb) if k.split(".")[0] in real and fa_.get(k, "<없음>") != fb.get(k, "<없음>"))
        bad = [k for k in diff if k not in allowed and not k.startswith("model.pseudo_sensor.")]
        check(f"{mine} vs {base}: 차이가 허용 목록뿐", not bad,
              f"차이 {len(diff)} 키(model.pseudo_sensor.* 제외 {[k for k in diff if not k.startswith('model.pseudo_sensor.')]}); 허용 밖 {bad}")
    # 1단계: 기준은 token_lidar(같은 1 GPU×누적4 변환) — 레시피 값(optimizer·runner·lr·EMA·배치·스트림 그룹)이 같아야 한다
    a, l, f = Config.fromfile(C1), Config.fromfile(L1), Config.fromfile(B1)
    same = all(a.get(x) == l.get(x) for x in ("optimizer", "optimizer_config", "lr_config", "runner", "fp16", "custom_hooks",
                                               "checkpoint_config", "num_iters_per_epoch", "backbone_cp_non_reentrant",
                                               "seed_rank_offset"))
    same &= a.data.samples_per_gpu == l.data.samples_per_gpu == 16 and a.data.num_stream_groups == l.data.num_stream_groups == 4
    same &= a.optimizer == f.optimizer and a.fp16 == f.fp16
    check("1단계 레시피 = token_lidar 1 GPU×누적4 변환 = LaQ-AD 최종(optimizer·fp16)", same,
          f"max_iters {a.runner.max_iters}, accum {a.optimizer_config.cumulative_iters}")
    # 파이프라인: 평가 동일, 학습 = LaQ-AD + 정답 읽기 1 단계 + Collect 키(1단계는 stream_group meta 도)
    for mine, base in ((C1, B1), (C2, B2), (C3, B3)):
        a, b = Config.fromfile(mine), Config.fromfile(base)
        check(f"{os.path.basename(os.path.dirname(mine))}: 평가 파이프라인 = LaQ-AD", a.data.test.pipeline == b.data.test.pipeline
              and a.data.val.pipeline == b.data.val.pipeline and a.data.test.ann_file == b.data.test.ann_file)
        ap = [dict(p) for p in a.data.train.pipeline]
        bp = [dict(p) for p in b.data.train.pipeline]
        i = [k for k, p in enumerate(ap) if p["type"] == "LoadPseudoSensorBEVTargets"]
        ok = len(i) == 1 and ap[i[0] - 1]["type"] == "LoadTeacherCacheNusc"
        ap.pop(i[0])
        ca, cb = ap[-1], bp[-1]
        ok &= ap[:-1] == bp[:-1] and ca["keys"] == list(cb["keys"]) + ["pseudo_sensor_target"]
        extra_meta = [k for k in ca["meta_keys"] if k not in cb["meta_keys"]]
        ok &= extra_meta == ([] if mine != C1 else ["stream_group"]) and a.data.train.ann_file == b.data.train.ann_file
        check(f"{os.path.basename(os.path.dirname(mine))}: 학습 파이프라인 = LaQ-AD + 정답 읽기", ok, f"추가 meta {extra_meta}")
    for mine, base in ((C2, B2), (C3, B3)):
        a, b = Config.fromfile(mine), Config.fromfile(base)
        same = all(a.get(x) == b.get(x) for x in ("optimizer", "optimizer_config", "lr_config", "runner", "fp16", "custom_hooks",
                                                   "checkpoint_config"))
        same &= a.data.samples_per_gpu == b.data.samples_per_gpu and a.data.num_stream_groups == b.data.num_stream_groups
        check(f"{os.path.basename(os.path.dirname(mine))}: 레시피 = LaQ-AD", same)


# ---------------- (9) ----------------
def test_build():
    print("(9) 전체 검출기 빌드", flush=True)
    a = Config.fromfile(C1)
    b = Config.fromfile(B1)
    for c in (a, b):
        c.model.img_backbone.init_cfg = None
        c.model.train_cfg = None
    ma = build_detector(a.model)
    mb = build_detector(b.model)
    ka, kb = set(ma.state_dict()), set(mb.state_dict())
    extra = sorted(ka - kb)
    check("LaQ-AD 키는 모두 있다", not (kb - ka), f"빠진 키 {sorted(kb - ka)[:5]}")
    check("추가 키는 pseudo_sensor.* 뿐", all(k.startswith("pseudo_sensor.") for k in extra), f"{len(extra)} 개")
    from mmcv.runner.checkpoint import get_state_dict
    check("mmcv 체크포인트 키(get_state_dict) = state_dict 키(strict 적재 가능)", set(get_state_dict(ma)) == ka,
          f"차이 {sorted(set(get_state_dict(ma)) ^ ka)[:5]}")
    n = sum(p.numel() for n_, p in ma.named_parameters() if n_.startswith("pseudo_sensor."))
    nt = sum(p.numel() for p in ma.parameters())
    print(f"    생성기 파라미터 {n / 1e6:.2f} M / 전체 {nt / 1e6:.2f} M ({n / nt:.1%})", flush=True)


if __name__ == "__main__":
    test_targets()
    test_loader()
    test_generator_b()
    test_generator_c()
    test_compose()
    test_attn()
    test_metrics()
    test_configs()
    test_build()
    print(f"\n실패 {len(FAIL)}: {FAIL}" if FAIL else "\n전부 통과", flush=True)
    sys.exit(1 if FAIL else 0)
