# 신규(2026-12-01): MeanFlow T2·운동학 손실 CPU 시험(문서 §10). 하나라도 어기면 AssertionError.
#   1) kin_terms(torch) = calib_kin.kin_np(numpy) (float64, 1e-9)
#   2) PlanMeanFlowHeadT2(게이트 0) 출력 = 같은 가중치 PlanMeanFlowHead 출력(비트), teacher_attn=False 도 같음
#   3) 게이트 ≠ 0 에서 JVP = 유한 차분(float64), 마스크된 토큰 값이 출력에 영향 없음, 표본 간 섞임 없음(그룹 g 의 출력은 g 의 K/V 만 씀)
#   4) 운동학 벌점: 정답 같은 매끈한 궤적 0, 출발 속도 불연속 궤적 > 0, 기울기 유한
#   5) 공여 로더: 공여 token 의 캐시를 *_mf 키로, 실제 키 불변, 표에 없는 token 은 KeyError
#   6) 생성 config 세 군(G·S·O) 모델 빌드 + 시작 가중치 로드(새 키는 plan_meanflow.* 만 missing)
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, "tools/navsim/meanflow_t2")
import tools.plan_meanflow_t2_register  # noqa: F401,E402
from projects.mmdet3d_plugin.models.decoder.noise_t import plan_meanflow_t2 as T2  # noqa: E402
from projects.mmdet3d_plugin.models.decoder.noise_t.plan_meanflow import PlanMeanFlowHead  # noqa: E402
from calib_kin import kin_np  # noqa: E402

torch.manual_seed(0)
# 1)
rng = np.random.default_rng(0)
cum = np.cumsum(rng.normal(size=(64, 8, 2)) + np.array([3.0, 0.0]), 1)
v0, a0 = rng.normal(size=(64, 2)), rng.normal(size=(64, 2))
a = kin_np(cum, v0, a0)
b = {k: v.numpy() for k, v in T2.kin_terms(torch.tensor(cum), torch.tensor(v0), torch.tensor(a0)).items()}
for k in a:
    assert np.allclose(a[k], b[k], atol=1e-9), k
print("[1] kin_terms = kin_np")
# 2)
kw = dict(embed_dims=256, ego_fut_ts=8, hidden_dims=64, num_blocks=3)
base = PlanMeanFlowHead(**kw).double()
for arg in (dict(teacher_attn=True), dict(teacher_attn=False)):
    h2 = T2.PlanMeanFlowHeadT2(**kw, kin_weight=0.0, n_heads=4, **arg).double()
    miss = h2.load_state_dict(base.state_dict(), strict=False)
    assert not miss.unexpected_keys and all(k.startswith("t_") for k in miss.missing_keys), miss
    for p in list(base.parameters()):
        torch.nn.init.normal_(p, std=0.05)
    h2.load_state_dict(base.state_dict(), strict=False)
    G, M, L = 3, 5, 7
    z, h, y = torch.randn(G * M, 16).double(), torch.randn(G * M, 256).double(), torch.randn(G * M, 16).double()
    t = torch.rand(G * M).double(); r = t * torch.rand(G * M).double()
    tkv = h2.teacher_kv(torch.randn(G, L, 256).double(), torch.ones(G, L, dtype=torch.bool)) if arg["teacher_attn"] else None
    assert torch.equal(base(z, r, t, h, y), h2(z, r, t, h, y, tkv)), arg
print("[2] 게이트 0 / T2 끔 = 부모 출력(비트)")
# 3)
h2 = T2.PlanMeanFlowHeadT2(**kw, kin_weight=0.0, n_heads=4).double()
for p in h2.parameters():
    torch.nn.init.normal_(p, std=0.1)
kv = torch.randn(G, L, 256).double(); mk = torch.ones(G, L, dtype=torch.bool); mk[1, -3:] = False
tkv = h2.teacher_kv(kv, mk)
v = torch.randn_like(z)
d = h2.dudt_jvp(z, r, t, h, y, v, tkv)
eps = 1e-6
fd = (h2(z + eps * v, r, t + eps, h, y, tkv) - h2(z - eps * v, r, t - eps, h, y, tkv)) / (2 * eps)
assert torch.allclose(d, fd, atol=1e-6), (d - fd).abs().max()
kv2 = kv.clone(); kv2[1, -3:] = 99.0
assert torch.allclose(h2(z, r, t, h, y, h2.teacher_kv(kv2, mk)), h2(z, r, t, h, y, tkv), atol=1e-12)
kv3 = kv.clone(); kv3[2] = torch.randn(L, 256).double()
o1, o3 = h2(z, r, t, h, y, tkv), h2(z, r, t, h, y, h2.teacher_kv(kv3, mk))
assert torch.equal(o1[:2 * M], o3[:2 * M]) and not torch.allclose(o1[2 * M:], o3[2 * M:])
print("[3] JVP = 유한 차분, 마스크·표본 분리 확인")
# 4)
thr = json.load(open("results/teacher_splat_mf_20261201/kin_calib.json"))["thr"]
tt = torch.arange(1, 9).double() * 0.5
smooth = torch.stack([10.0 * tt, 0 * tt], -1)[None]                     # 10 m/s 등속
p0 = T2.kin_penalty(T2.kin_terms(smooth, torch.tensor([[10.0, 0]]).double(), torch.zeros(1, 2).double()), thr)
jump = smooth.clone().requires_grad_(True)
p1 = T2.kin_penalty(T2.kin_terms(jump, torch.tensor([[5.0, 0]]).double(), torch.zeros(1, 2).double()), thr)
p1.sum().backward()
assert float(p0) == 0.0 and float(p1) > 0 and torch.isfinite(jump.grad).all()
print(f"[4] 운동학 벌점 매끈 0, 불연속 {float(p1):.3f}")
# 5)
from mmcv import Config  # noqa: E402
cfgS = Config.fromfile("configs/navsim/v2_teacher/meanflow_t2_20261201/test_S.py")
spec = [p for p in cfgS.data.test.pipeline if p["type"] == "LoadTeacherDonorNavsim"][0]
spec = {k: v for k, v in spec.items() if k != "type"}
ld = T2.LoadTeacherDonorNavsim(**spec)
tok = next(iter(ld.donor))
from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading import LoadTeacherCacheNusc  # noqa: E402
real = LoadTeacherCacheNusc(**{k: v for k, v in spec.items() if k != "map_file"})
o = ld(real(dict(token=tok)))
o_d = real(dict(token=ld.donor[tok]))
assert o["token"] == tok and torch.equal(o["qwen_hidden_mf"].data, o_d["qwen_hidden"].data)
assert not torch.equal(o["qwen_hidden_mf"].data, o["qwen_hidden"].data)
assert torch.equal(o["qwen_hidden"].data, real(dict(token=tok))["qwen_hidden"].data)
try:
    ld(dict(token="__없는__")); raise AssertionError("KeyError 기대")
except KeyError:
    pass
print("[5] 공여 로더 확인")
# 6)
from mmdet.models import build_detector as build_model  # noqa: E402
sd = torch.load("results/grpo_navsim_safe_20261116/runs/full_s0/final_ema.pth", map_location="cpu")
sd = sd.get("state_dict", sd)
for arm in "GSO":
    c = Config.fromfile(f"configs/navsim/v2_teacher/meanflow_t2_20261201/ft_{arm}_s0.py")
    m = build_model(c.model)
    res = m.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys[:5]
    assert all(k.startswith("head.onedecoder_head.plan_meanflow.") for k in res.missing_keys), [k for k in res.missing_keys
                                                                                             if "plan_meanflow" not in k][:5]
    pm = m.head.onedecoder_head.plan_meanflow
    n_t2 = sum(p.numel() for n, p in pm.named_parameters() if n.startswith("t_"))
    print(f"[6] {arm}: 빌드·로드 OK, 새 키 {len(res.missing_keys)}, T2 매개변수 {n_t2}, 교사 출처 {pm.teacher_source}·T2 {pm.teacher_attn}")
print("ALL OK")
