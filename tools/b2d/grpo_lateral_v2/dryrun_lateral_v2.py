# 수정(2026-11-25): B2D GRPO 횡 항 v2 체인 건식 실행(CHAIN_DRYRUN=1) 본체 — 새 파일. CPU 만, 파일 생성 없음.
"""(1) 설정: v2 full_s0·b1_s0 를 v2 로더로 읽어 11-24 설정과 다른 키가 sel_spat_lat 하나뿐인지, 모델 config 정적 검사(11-24 dryrun 재사용).
(2) 학습 루프 경로: install(g) 뒤 실제 LateralV2Scorer(spawn 2 작업자)·실제 plan_bundle 감싸기(가짜 디코더 출력)·실제 _frame_list 감싸기로
    작은 CPU 묶음을 제출 → LateralV2Trainer.finish_mb(→ 11-24 → 기존 Trainer.finish_mb) 1 회: 손실 유한, μ·선택 logit 기울기, v2 감시 버퍼,
    cls 목표 = cls_target(r_sel48) 확인.
(3) 개방루프 지표 도구(11-24 dryrun 의 step_metric_tool 그대로 — 판정 도구는 바꾸지 않았다).
사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/grpo_lateral_v2/dryrun_lateral_v2.py <MODEL_CFG>
"""
import os
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "grpo_lateral"))
sys.path.insert(0, str(HERE.parent / "grpo"))
sys.path.insert(0, str(HERE.parent))


def step_config(mcfg):
    import dryrun_lateral as D1
    import train_loop_lateral_v2 as V2
    D1.step_config(mcfg)                                          # 11-24 설정 = 기존 + lat_d0·prog_sym (그대로 단언)
    gs = {}
    for r in ("full_s0", "b1_s0"):
        g = V2.load_grpo_lateral_v2(f"configs/b2d/v2_teacher/grpo_lateral_v2/{r}.py", [], False)
        o = V2.TLL.load_grpo_lateral(f"configs/b2d/v2_teacher/grpo_lateral/{r}.py", [], False)
        diff = {k for k in set(g) | set(o) if g.get(k) != o.get(k)}
        assert diff == {"sel_spat_lat"} and g["sel_spat_lat"] is True, diff
        print(f"[설정 v2] {r}: 11-24 대비 다른 키 = {sorted(diff)}")
        gs[r] = g
    return V2, gs["full_s0"]


def step_loop(V2, g):
    import torch
    import b2d_advantage as AD
    import b2d_policy as PO
    V2.install(g)
    assert V2.TL.Scorer is V2.LateralV2Scorer and V2.AD.scene_advantage is V2.scene_advantage_v2
    M, G, B = g["M"], g["G"], 3
    rng = np.random.default_rng(0)
    gts = [np.stack([np.zeros(6), 2.0 * np.arange(1, 7)], -1),
           np.array([[0, 2], [0.5, 4], [1.5, 6], [2.5, 8], [3.0, 10], [3.0, 12]], float),
           np.stack([np.zeros(6), 2.0 * np.arange(1, 7)], -1)]
    toks = ["t0", "t1", "t0"]                                    # 같은 token 두 번(두 번째는 BC 만 — 기존 규칙)
    mu48 = torch.tensor(np.stack([gt[None] + rng.normal(0, 0.4, (48, 6, 2)) for gt in gts]), dtype=torch.float32, requires_grad=True)
    torch.manual_seed(0)
    sel = torch.randn(B, 48, requires_grad=True)
    temp = torch.diff(torch.cat([torch.zeros(B, 48, 1, 2), mu48], 2), dim=2).reshape(B, 48, 12)
    spat_d = torch.diff(torch.cat([torch.zeros(B, 48, 1, 2), mu48.detach() * torch.tensor([1.0, 2.0])
                                   + torch.tensor(rng.normal(0, 0.5, (B, 48, 1, 2)), dtype=torch.float32)], 2), dim=2).reshape(B, 48, 12)
    pdec = types.SimpleNamespace(num_group=2, anchor_types=[V2.TL.RO.EVAL_TYPE, V2.TL.RO.SEL_TYPE])
    det = types.SimpleNamespace(head=types.SimpleNamespace(onedecoder_head=types.SimpleNamespace(plan_decoder=pdec)))
    outs = [None, None, None, dict(prediction=[torch.cat([temp, spat_d], 2)], classification=[torch.cat([sel[..., None]] * 2, 2)]), None]

    tr = object.__new__(V2.LateralV2Trainer)
    tr.torch = torch
    tr.B, tr.accum, tr.M, tr.G = B, 1, M, G
    tr.g = g
    tr.variant, tr.rl, tr.step, tr.mu_ref = "Full", True, 0, None
    tr.sig, tr.sigma_ref = PO.sigma_table(0.5), 0.15
    tr.stats = dict(dup_tokens=0, frames_bc_only=0, frames_rl=0, static_modes=0)
    tr._lat_buf, tr._v2_buf = [], []
    box = np.array([[5.0, 6.0, 0, 2, 4, 1.5, -np.pi / 2, 0, 0]], np.float32)
    attr = np.zeros((1, 34), np.float32); attr[0, 12:18] = 1; attr[0, 27] = 14
    orig_fl = V2.TL.Trainer._frame_list
    V2.TL.Trainer._frame_list = lambda self, data: [dict(b=b, tok=toks[b], gt=gts[b], valid=True, boxes=box, attr=attr) for b in range(B)]
    sc = V2.LateralV2Scorer(2)
    try:
        V2.TLL._SPAT.pop("spat", None)
        s_, mu_ = V2.TL.RO.plan_bundle(det, outs)                 # 실제 감싸기(설치된 것)
        assert torch.equal(s_, sel) and torch.allclose(mu_, mu48, atol=1e-5)
        fl = tr._frame_list(None)
        mu_np, sel_np = mu48.detach().double().numpy(), sel.detach().double().numpy()
        jobs, fr, seen = [], [], set()
        for f in fl:                                             # 기존 forward_mb 와 같은 작업 구성
            if f["tok"] in seen:
                continue
            seen.add(f["tok"])
            top = PO.top_modes(sel_np[f["b"]], M)
            cands, E, eta = PO.policy_candidates(mu_np[f["b"]], top, f["tok"], tr.sig, g["seed"], 0, G)
            jobs.append(dict(tok=f["tok"], cands=cands, gt=f["gt"], boxes=f["boxes"], attr=f["attr"]))
            fr.append(dict(b=f["b"], tok=f["tok"], top=top, gt=f["gt"], E=E, eta=eta))
        futs = sc.submit((0, 0), jobs)
        res = {}
        for fu in futs:
            res.update(fu.result()["out"])
        spat_np = V2.TLL._SPAT.pop("spat")
        for f in fr:
            o = res[f["tok"]]
            D, fs = __import__("b2d_reward_lateral_v2").spat_lateral48(spat_np[f["b"]], f["gt"], 1.0)
            assert np.array_equal(o["spat_lat_mean48"], D) and np.array_equal(o["r_sel48"], o["r"][:48] * fs)
            r = AD.scene_advantage(o, M, G, mu_np[f["b"]], f["gt"], "Full")
            assert np.allclose(r["cls_target"], AD.cls_target(o["r_sel48"]), atol=0)
        pm = dict(k=0, sel=sel, mu48=mu48, L_bc=None, mu_np=mu_np, sel_np=sel_np, frames=fr, futs=[], N=len(fr) * M * G, spat_np=spat_np)
        terms, rec = tr.finish_mb(pm, res, False)
        tot = sum(terms.values())
        tot.backward()
        assert torch.isfinite(tot) and mu48.grad is not None and mu48.grad.abs().sum() > 0 and sel.grad.abs().sum() > 0
        assert len(tr._v2_buf) == len(fr) == 2 and np.isfinite(np.asarray(tr._v2_buf)).all()
        a = np.asarray(tr._v2_buf)
        print(f"[학습 루프 v2] 손실 항 {sorted(terms)} = {float(tot):.4g}, |∇μ| {float(mu48.grad.norm()):.3g}, |∇sel| {float(sel.grad.norm()):.3g}, "
              f"단계 {rec['stage']}, 배포 r_sel {a[:, 0].mean():.3f}, f_spat {a[:, 1].mean():.3f}, 선택 손해 {a[:, 2].mean():.3f} m, "
              f"H(t) {a[:, 3].mean():.3f}, KL(t‖p) {a[:, 4].mean():.3f}, 순위 상관 {a[:, 5].mean():.3f}")
        assert a.shape[1] == 6 and (a[:, 3] <= np.log(48) + 1e-9).all() and (a[:, 4] >= -1e-12).all() and (np.abs(a[:, 5]) <= 1).all()
    finally:
        sc.close()
        V2.TL.Trainer._frame_list = orig_fl


def main():
    os.chdir(ROOT)
    V2, g = step_config(sys.argv[1])
    step_loop(V2, g)
    import dryrun_lateral as D1
    D1.step_metric_tool()
    print("dryrun_lateral_v2: 통과")


if __name__ == "__main__":
    main()
