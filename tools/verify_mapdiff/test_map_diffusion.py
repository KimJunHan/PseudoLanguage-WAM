# 수정(2026-11-26): 사용자 지시 "지도 — 언어 기반 확산 정제 관문" — 새 시험(CPU). 정제기·디코더 감싸기·config 를 확인한다.
"""사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_mapdiff/test_map_diffusion.py
GPU 실제 자료 시험(디코더 정합 쿼리 비트 동일 등)은 tools/verify_mapdiff/test_map_diffusion_gpu.py."""
import copy
import sys

import torch
from mmcv import Config
from mmcv.utils import build_from_cfg
from mmcv.cnn.bricks.registry import PLUGIN_LAYERS

import projects.mmdet3d_plugin  # noqa: F401  (레지스트리)
import tools.map_diffusion_register  # noqa: F401
from projects.mmdet3d_plugin.models.decoder.map_diffusion import MapLangDiffusionRefiner, SparseOneDecoderMapDiff
from projects.mmdet3d_plugin.models.decoder.unified_decoder import SparseOneDecoder

D = "configs/nuscenes/v2_teacher/stage1/map_diff_gate"
N_OK = [0]


def ok(cond, msg):
    if not cond:
        print("FAIL", msg); sys.exit(1)
    N_OK[0] += 1
    print("ok  ", msg)


def flat(d, p=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(flat(v, p + str(k) + "."))
        else:
            o[p + str(k)] = repr(v)
    return o


def diff(a, b):
    fa, fb = flat(a), flat(b)
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


# ---------------------------------------------------------------- T0 config
L = Config.fromfile(f"{D}/arm_lang.py")._cfg_dict.to_dict()
M = Config.fromfile(f"{D}/arm_mask.py")._cfg_dict.to_dict()
TL = Config.fromfile(f"{D}/test_lang.py")._cfg_dict.to_dict()
TM = Config.fromfile(f"{D}/test_mask.py")._cfg_dict.to_dict()
OFF = Config.fromfile("configs/nuscenes/v2_teacher/stage1/dn_gate/arm_off.py")._cfg_dict.to_dict()
d = diff(L, M)
ok(set(d) == {"run_name", "model.head.onedecoder_head.map_refiner.teacher_mode", "map_refiner.teacher_mode"} or
   set(d) == {"run_name", "model.head.onedecoder_head.map_refiner.teacher_mode"}, f"lang↔mask 차이 = teacher_mode·run_name {d}")
d = [k for k in diff(L, OFF) if not k.startswith("map_refiner")]
ok(all(k.startswith("model.head.onedecoder_head.map_refiner") or k in (
    "run_name", "model.head.onedecoder_head.type", "custom_imports.imports") for k in d), f"lang↔DN 끔 갈래 차이는 정제기 관련만 {d}")
hl = L["model"]["head"]["onedecoder_head"]; ht = TL["model"]["head"]["onedecoder_head"]
ok(hl["map_refiner"] == ht["map_refiner"] and hl["map_refiner_loss"] == ht["map_refiner_loss"], "학습·평가 config 정제기 설정 같음(lang)")
ok(M["model"]["head"]["onedecoder_head"]["map_refiner"] == TM["model"]["head"]["onedecoder_head"]["map_refiner"], "학습·평가 config 정제기 설정 같음(mask)")

# ---------------------------------------------------------------- 정제기(CPU: 변형 집계 파이썬 경로, 드롭아웃 0)
torch.manual_seed(0)


def build(mode="on"):
    c = copy.deepcopy(hl["map_refiner"])
    c["teacher_mode"] = mode
    c["deformable"]["use_deformable_func"] = False
    c["deformable"]["attn_drop"] = 0.0
    r = build_from_cfg(c, PLUGIN_LAYERS)
    for l in r.layers:
        l.deform.init_weight()
    r.init_weights()
    return r.eval()


B, Q, Lt = 2, 7, 33
fm = [torch.randn(B, 6, 256, 8 // s, 22 // s) for s in (1, 1, 1, 1)]   # 수준 4 개(크기는 시험용)
proj = torch.eye(4).repeat(B, 6, 1, 1); proj[..., 0, 3] = 100.0; proj[..., 1, 3] = 50.0; proj[..., 2, 2] = 1.0
metas = dict(projection_mat=proj, image_wh=torch.tensor([704.0, 256.0]).repeat(B, 6, 1),
             qwen_hidden=torch.randn(B, Lt, 1536).bfloat16(), qwen_mask=torch.ones(B, Lt, dtype=torch.uint8))
pred = torch.randn(B, Q, 40) * 5
cls = torch.randint(0, 3, (B, Q))

r = build("on")
ok(sum(p.numel() for p in r.parameters()) == sum(p.numel() for p in build("mask").parameters()), "on/mask 매개변수 수 같음")
t = torch.full((B, Q), 20)
kv, kpm = r.teacher_kv(metas["qwen_hidden"], metas["qwen_mask"])
o = r.denoise(pred, t, cls, fm, metas, kv, kpm)
ok(all(torch.allclose(x, pred, atol=1e-5) for x in o), "T1 초기(정제량 머리 0): 잡음 제거기 x0^ = x_t")
out = r.sample(pred, cls, fm, metas)
a20, a10 = r.alpha_bar[20], r.alpha_bar[10]
fac = a10.sqrt() + (1 - a10).sqrt() * (1 - a20.sqrt()) / (1 - a20).sqrt()   # x0^=x_t 일 때 DDIM 한 걸음의 배율
ok(torch.allclose(out, pred * fac, atol=1e-4) and abs(float(fac) - 1) < 2e-3, f"T1 초기 표본 = 해석값(배율 {float(fac):.5f})")
ok(len(o) == 2 and all(x.shape == (B, Q, 40) for x in o), "T1 계층별 출력 모양 (B,Q,40) × 2")


def perturb(rr):
    with torch.no_grad():
        for h in rr.delta_heads:
            h[-1].weight.normal_(0, 0.02); h[-1].bias.normal_(0, 0.02)
        for l in rr.layers:
            l.gate.fill_(0.5)
    return rr


# T2 교사 가림
torch.manual_seed(1)
rm = perturb(build("mask"))
m2 = dict(metas, qwen_hidden=torch.randn(B, Lt, 1536).bfloat16())
a1, a2 = rm.sample(pred, cls, fm, metas), rm.sample(pred, cls, fm, m2)
ok(torch.equal(a1, a2), "T2 mask: 교사 토큰 내용을 바꿔도 출력 비트 동일(정보 0)")
ok(not torch.equal(a1, pred), "T2 mask: 정제기는 동작(출력 ≠ 입력)")
rl = perturb(build("on")); rl.load_state_dict(rm.state_dict())
b1, b2 = rl.sample(pred, cls, fm, metas), rl.sample(pred, cls, fm, m2)
ok((b1 - b2).abs().max() > 1e-4, f"T2 on: 교사 토큰이 바뀌면 출력이 바뀜(최대 차 {(b1 - b2).abs().max():.2e})")
ok(rm.teacher_kv(metas["qwen_hidden"], None)[0].std(1).max() < 1e-6, "T2 mask: K/V 가 토큰 위치마다 같은 상수")
try:
    rl.teacher_kv(None, None); ok(False, "qwen_hidden 없음 → 오류")
except RuntimeError:
    ok(True, "T2 qwen_hidden 없음 → 오류(조용히 건너뛰지 않음)")

# T3 그룹 분리 · 패딩: 패딩 자리 값을 바꿔도 유효 자리 출력 동일
pad = torch.zeros(B, Q, dtype=torch.bool); pad[:, -3:] = True
x2 = pred.clone(); x2[pad] = torch.randn(int(pad.sum()), 40) * 9
c1 = rl.denoise(pred, t, cls, fm, metas, kv, kpm, key_padding=pad)[-1]
c2 = rl.denoise(x2, t, cls, fm, metas, kv, kpm, key_padding=pad)[-1]
ok(torch.allclose(c1[~pad], c2[~pad], atol=1e-5), f"T3 패딩 자리 내용이 유효 자리 출력에 영향 없음(최대 차 {(c1[~pad] - c2[~pad]).abs().max():.1e})")
c3 = rl.denoise(pred[:, :4], t[:, :4], cls[:, :4], fm, metas, kv, kpm)[-1]
ok(torch.allclose(c1[:, :4], c3, atol=1e-5), "T3 패딩 = 그 자리가 없는 것과 같음(그룹 크기 무관)")
# 배치 표본 간 독립
c4 = rl.denoise(pred[:1], t[:1], cls[:1], [f[:1] for f in fm],
                dict(projection_mat=proj[:1], image_wh=metas["image_wh"][:1], qwen_hidden=None), kv[:1], None)[-1]
ok(torch.allclose(c4[0], rl.denoise(pred, t, cls, fm, metas, kv, kpm)[-1][0], atol=1e-5), "T3 표본끼리 독립(배치 차원)")

# T4 잡음 GT
gts = [torch.randn(5, 38, 40) * 5, torch.zeros(0, 38, 40), torch.randn(9, 38, 20, 2) * 5]
gcl = [torch.randint(0, 3, (5,)), torch.zeros(0, dtype=torch.long), torch.randint(0, 3, (9,))]
dd = rl.noised_gt(gts, gcl, "cpu")
ok(dd["x_t"].shape == (3, 9, 40) and dd["pad"].sum() == 3 * 9 - 14, "T4 잡음 GT 모양·패딩 수")
ok(torch.equal(dd["x0"][0, :5], gts[0][:, 0]) and torch.equal(dd["x0"][2], gts[2][:, 0].flatten(1)), "T4 목표 = 순열 0")
ok(int(dd["t"].min()) >= 1 and int(dd["t"].max()) <= 50, "T4 t ∈ [1, 50]")
ok(bool(dd["attn_pad"][1, 0] == False) and bool(dd["pad"][1].all()), "T4 GT 0 개 표본: 어텐션용 한 자리 열림, 손실 자리 없음")
big = [torch.zeros(4000, 2, 40)]
torch.manual_seed(3)
dz = rl.noised_gt(big, [torch.zeros(4000, dtype=torch.long)], "cpu")
u = rl.to_unit(dz["x_t"])[0]; tt = dz["t"][0]
z = u / (1 - rl.alpha_bar[tt]).sqrt()[:, None]
ok(abs(float(z.std()) - 1.0) < 0.02, f"T4 잡음 척도 = √(1−ᾱ_t) (표준화 표준편차 {float(z.std()):.3f})")
ok(abs(float(torch.corrcoef(torch.stack([z[:, 0], z[:, 2]]))[0, 1]) - 0.5) < 0.05, "T4 요소 전체 이동 몫(같은 축 꼭짓점 상관 ≈ 0.5)")
try:
    rl.noised_gt([torch.full((1, 2, 40), float("nan"))], [torch.zeros(1, dtype=torch.long)], "cpu"); ok(False, "비유한 GT → 오류")
except RuntimeError:
    ok(True, "T4 비유한 GT → 오류(멈춤)")

# T5 DDIM 공식: 잡음 제거기가 참 x0 를 내면 t_star → 0 표본 = x0
x0 = torch.randn(B, Q, 40) * 5
ab = rl.alpha_bar[20]
xs = rl.to_metric(ab.sqrt() * rl.to_unit(x0) + (1 - ab).sqrt() * torch.randn(B, Q, 40))
orig = rl.denoise
calls = []
rl.denoise = lambda x, t, *a, **k: (calls.append(int(t[0, 0])), [x0])[1]
ok(torch.allclose(rl.sample(xs, cls, fm, metas), x0, atol=1e-5) and calls == [20, 10], f"T5 DDIM 걸음 {calls}, 참 x0 복원")
rl.denoise = orig

# T6 디코더 감싸기(부모 forward 대역): 학습 = 부모 출력 그대로, 평가 = 마지막 층만 교체·정제 전 값 보존
class Fake:
    pass


dec = SparseOneDecoderMapDiff.__new__(SparseOneDecoderMapDiff)
torch.nn.Module.__init__(dec)
dec.map_refiner = perturb(build("on"))
dec._md_ctx = None
mp = [torch.randn(B, Q, 40) for _ in range(6)]
mc = [torch.randn(B, Q, 3) for _ in range(6)]
fake_out = ({"x": 1}, dict(prediction=list(mp), classification=mc, quality=[None] * 6), None, None, None)
orig_fwd = SparseOneDecoder.forward
SparseOneDecoder.forward = lambda self, img, f, m: (fake_out[0], dict(fake_out[1], prediction=list(mp)), None, None, None)
dec.train()
o = dec.forward(None, fm, metas)
ok(all(a is b for a, b in zip(o[1]["prediction"], mp)) and "prediction_unrefined" not in o[1], "T6 학습: 부모 지도 출력 그대로(정제기 결과 섞이지 않음)")
ok(dec._md_ctx is not None, "T6 학습: 손실용 문맥 저장")
dec.eval()
o = dec.forward(None, fm, metas)
ok(all(a is b for a, b in zip(o[1]["prediction"][:-1], mp[:-1])) and o[1]["prediction_unrefined"] is mp[-1], "T6 평가: 1~5 층·정제 전 값 그대로")
ok(not torch.equal(o[1]["prediction"][-1], mp[-1]), "T6 평가: 마지막 층 = 정제 값")
ok(o[0] is fake_out[0], "T6 평가: 검출 출력 그대로")
SparseOneDecoder.forward = orig_fwd

# T7 (검토 SHOULD-3) 정제기 손실 경로: 항등 정제기(0 초기화)에서 실제 그룹 손실 = smooth L1(정규화 예측, 정규화 정합 GT) 의 정의값
import torch.nn.functional as F
from mmdet.core.bbox.builder import build_sampler  # noqa
from mmcv.utils import build_from_cfg as _b
from mmdet.core.bbox.builder import BBOX_SAMPLERS
dec.map_sampler = _b(hl["map_sampler"] if "map_sampler" in hl else
                     Config.fromfile("configs/nuscenes/v2_teacher/stage1/train.py").model.head.onedecoder_head.map_sampler, BBOX_SAMPLERS)
dec.map_refiner = build("on"); dec.map_refiner.train()
dec.md_w_real, dec.md_w_noise, dec.md_beta = 5.0, 5.0, 0.01
dec._md_ctx = dict(feature_maps=fm, metas=metas)
tgt = torch.zeros(B, Q, 40); tgt[0, :3] = torch.randn(3, 40) * 5; tgt[1, 2] = torch.randn(40) * 5
dec._md_assign = (None, tgt, None)
mo_ = dict(prediction=[mp[-1]], classification=[mc[-1]])
gts2 = [torch.randn(4, 38, 40) * 5, torch.randn(1, 38, 40) * 5]
L_ = dec.loss_map_refiner(mo_, dict(gt_map_pts=gts2, gt_map_labels=[torch.randint(0, 3, (4,)), torch.randint(0, 3, (1,))]))
ok(sorted(L_) == sorted([f"map_refine_loss_real_{k}" for k in range(2)] + [f"map_refine_loss_noise{g}_{k}" for g in range(2) for k in range(2)]),
   f"T7 손실 키 6 개 {sorted(L_)}")
val = (tgt != 0).any(-1)
nrm = dec.map_sampler.normalize_line
want = F.smooth_l1_loss(nrm(dec.map_refiner.to_metric(dec.map_refiner.to_unit(mp[-1]))), nrm(tgt), beta=0.01, reduction="none").sum(-1)[val].sum() / val.sum()
got = L_["map_refine_loss_real_0"] + L_["map_refine_loss_real_1"]
ok(torch.allclose(got, 5.0 * want, rtol=1e-5), f"T7 실제 그룹 손실 = 정의값({float(got):.4f} vs {float(5 * want):.4f})")
ok(all(torch.isfinite(v) for v in L_.values()), "T7 잡음 그룹 손실 유한")
dec._md_assign = (None, torch.zeros(B, Q, 40), None)
L0 = dec.loss_map_refiner(mo_, dict(gt_map_pts=[torch.zeros(0, 38, 40)] * 2, gt_map_labels=[torch.zeros(0, dtype=torch.long)] * 2))
ok(all(float(v) == 0 for v in L0.values()) and len(L0) == 6, "T7 GT 없는 배치: 손실 6 키 모두 0")
# T8 (검토 SHOULD-4) 정제기 키 없는 체크포인트 → 오류
sd_ = {k: v for k, v in dec.state_dict().items() if not k.startswith("map_refiner.delta_heads")}
try:
    dec.load_state_dict(sd_, strict=False); ok(False, "정제기 키 빠진 state_dict → 오류")
except RuntimeError:
    ok(True, "T8 정제기 키 빠진 체크포인트(strict=False 여도) → 오류")

print(f"\n모두 통과 {N_OK[0]} 항목")
