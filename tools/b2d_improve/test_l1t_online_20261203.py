# 수정(2026-12-03): 새 파일 — l1t_online.L1TGate 배관 CPU 시험(O 군, 시드 0): 가짜 모델·디코더로 select 감싸기·feat 걸기·query 출력과
#   같은 입력을 학습 머리에 직접 넣은 값이 같은지, select 출력이 원본과 같은지 확인한다.
import os, sys
import numpy as np, torch, torch.nn as nn
R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"; sys.path.insert(0, f"{R}/tools/b2d_improve"); sys.path.insert(0, R)
import l1t_online as LO

AT = [("temp", "5hz"), ("spat", "2m"), ("temp", "2hz"), ("spat", "5m")]


class PD:
    anchor_types = AT; anchor_refer = ("spat", "2m"); with_rescore = False

    def select(self, ego, det, mot, cls_preds, reg_preds, data):
        return ("orig", int(cls_preds[1][0, 0].argmax()))


class Ref(nn.Module):
    def __init__(self):
        super().__init__(); self.plan_cls_branch = nn.Identity()


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Module(); self.head.onedecoder_head = nn.Module()
        self.head.onedecoder_head.plan_refine = nn.ModuleList([Ref(), Ref()])
        self.head.onedecoder_head.plan_decoder = PD()

    def forward(self, q, cls_preds, reg_preds):
        for r in self.head.onedecoder_head.plan_refine:
            r.plan_cls_branch(q)
        return self.head.onedecoder_head.plan_decoder.select(None, dict(prediction=[]), dict(prediction=[]), cls_preds, reg_preds, None)


class TIM:
    def __init__(self, m): self._model = m
    def __call__(self, *a): return self._model(*a)
    def __getattr__(self, n): return getattr(self._model, n)


class Agent:
    device = "cpu"; _teacher_cur = None


ag = Agent(); ag.model = TIM(Model())
g = LO.L1TGate(f"{R}/results/b2d_improve_20261203/l1t", "O", 0, ag)
rng = np.random.default_rng(0); fails = 0
for _ in range(20):
    q = torch.randn(1, 48, 256)
    cls = [torch.randn(1, 1, 48) for _ in AT]; reg = [torch.randn(1, 1, 48, 6, 2) for _ in AT]
    out = ag.model(q, cls, reg)
    fails += out != ("orig", int(cls[1][0, 0].argmax()))
    p, s = g.query()
    rec = dict(cls=cls[1][0, 0].numpy(), reg2=reg[2][0, 0].numpy(), coll_box=np.zeros(48, bool))
    x0 = (LO.x0_33(rec) - g._mu) / g._sd
    with torch.no_grad():
        P = torch.softmax(g._m(torch.as_tensor(x0, dtype=torch.float32), q), -1)[0].numpy()
    fails += abs(p - (P[1] + P[2])) > 1e-6 or s != (1.0 if P[1] >= P[2] else -1.0)
z = np.load(f"{R}/results/b2d_teacher_rerank_20261202/prep_s0_val.npz")
bad = 0
for i in range(0, len(z["X0"]), 7):
    rec = dict(cls=z["cls"][i], reg2=z["reg"][i, 2], coll_box=z["X0"][i, :, 32] > 0.5)
    bad += not np.array_equal(LO.x0_33(rec)[0], z["X0"][i])
print("X0 불일치 표본", bad); fails += bad
print("FAILS", fails)
sys.exit(1 if fails else 0)
