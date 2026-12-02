# 수정(2026-11-30): 새 파일 — 앙상블 지도 증류 CPU 시험(docs/nusc_gpu2_direction_20261130.md §2).
#   T1 fuse_map_frame = tools/lang_distill_study/ensemble_fuse.py fuse_map(11-25 고정 규칙)과 같은 선·점수·클래스(무작위 프레임 200 개).
#   T2 config 대조: arm_ens 와 arm_base 의 펼친 config 차이 = model.type·distill_*·custom_imports·run_name 뿐, arm_base 와 ../lang/stage2/train_ddp1.py
#      차이 = lr_config·runner·custom_imports·run_name(+cumulative_iters 동일값)뿐.
#   T3 (FULL=1) 학생 모델 CPU 생성: 교사 3 개 strict 적재·동결·state_dict 밖, 학생 키 = 평가 모델(test_e3_nuim.py) 키.
import os
import sys
import numpy as np
sys.path.insert(0, ".")
from tools.lang_distill_study.ensemble_fuse import fuse_map
import projects.mmdet3d_plugin  # noqa: E402,F401
from projects.mmdet3d_plugin.models.distill.ensemble_map_distill import fuse_map_frame  # noqa: E402

rng = np.random.default_rng(0)
ok = True
for it in range(200):
    M, Q, C = 3, 100, 3
    base = rng.normal(0, 15, (Q, 20, 2))
    probs, pts, preds = [], [], []
    for m in range(M):
        logit = rng.normal(-3, 2, (Q, C))
        p = 1 / (1 + np.exp(-logit))
        v = base + rng.normal(0, 0.6, (Q, 20, 2))
        flip = rng.random(Q) < 0.3
        v[flip] = v[flip, ::-1]
        probs.append(p.astype(np.float32)); pts.append(v.astype(np.float32))
        preds.append(dict(vectors=[x for x in v.astype(np.float32)], scores=p.max(1).astype(np.float32), labels=p.argmax(1)))
    rv, rs, rl = fuse_map(preds, 50)
    fp, fv, fs, fl = fuse_map_frame(probs, pts, 50)
    e1 = np.abs(np.stack(rv) - fv).max(); e2 = np.abs(rs - fs).max(); e3 = (rl != fl).sum()
    e4 = np.abs(fp[np.arange(50), fl] - fs).max()
    if not (e1 < 1e-4 and e2 < 1e-6 and e3 == 0 and e4 < 1e-9):
        ok = False; print("T1 FAIL", it, e1, e2, e3, e4); break
print("T1", "PASS" if ok else "FAIL", "(fuse_map_frame = ensemble_fuse.fuse_map, 200 프레임)")

from mmcv import Config  # noqa: E402


def flat(d, p=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(flat(v, p + str(k) + "."))
        else:
            o[p + str(k)] = repr(v)
    return o


G = "configs/nuscenes/dn_final/lang_ensmap_gate/"
A = flat(Config.fromfile(G + "arm_ens.py")._cfg_dict.to_dict())
B = flat(Config.fromfile(G + "arm_base.py")._cfg_dict.to_dict())
R = flat(Config.fromfile("configs/nuscenes/dn_final/lang/stage2/train_ddp1.py")._cfg_dict.to_dict())
d1 = sorted(k for k in set(A) | set(B) if A.get(k, "<없음>") != B.get(k, "<없음>"))
allow1 = lambda k: k in ("model.type", "run_name") or k.startswith("model.distill_") or k.startswith("distill_") or k.startswith("custom_imports") or k == "_S1"
d2 = sorted(k for k in set(B) | set(R) if B.get(k, "<없음>") != R.get(k, "<없음>"))
allow2 = lambda k: k.startswith("lr_config") or k.startswith("runner") or k.startswith("custom_imports") or k == "run_name"
bad1 = [k for k in d1 if not allow1(k)]; bad2 = [k for k in d2 if not allow2(k)]
print("T2", "PASS" if not bad1 and not bad2 else "FAIL", "E−B 차이:", d1, "| B−기준 차이:", d2, "| 허용 밖:", bad1, bad2)
ok = ok and not bad1 and not bad2
print("  B max_iters", B["runner.max_iters"], "lr", B["lr_config.policy"], B["lr_config.horizon_iters"], "load_from", B["load_from"])

if os.environ.get("FULL") == "1":
    import torch
    from mmdet.models import build_detector
    import importlib
    for m in ["tools.plan_diffusion_map_register", "tools.nusc_pilot_register", "tools.ens_map_distill_register"]:
        importlib.import_module(m)
    cfg = Config.fromfile(G + "arm_ens.py")
    model = build_detector(cfg.model)
    T = model._teacher
    sk = set(model.state_dict().keys())
    te = Config.fromfile("configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py")
    ek = set(build_detector(te.model).state_dict().keys())
    tr = sum(p.requires_grad for t in T for p in t.parameters())
    inside = any(id(p) in {id(q) for q in model.parameters()} for t in T for p in t.parameters())
    t3 = len(T) == 3 and tr == 0 and not inside and sk == ek and all(not t.training for t in T)
    print("T3", "PASS" if t3 else "FAIL", f"교사 {len(T)}, 학습 가능 교사 매개변수 {tr}, 학생 안 {inside}, 학생 키 {len(sk)} = 평가 키 {len(ek)}: {sk == ek}")
    ok = ok and t3
print("ALL", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
