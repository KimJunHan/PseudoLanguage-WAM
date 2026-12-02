# 수정(2026-11-25): B2D GRPO 횡 항 v2(선택 목표에 spat-2m 횡 계수) CPU 단위 시험 — 새 파일. 설계 docs/b2d_grpo_lateral_v2_20261125.md §6.
"""1 spat_lateral48: GT 위 경로 D 0·f 1, 직선 GT 횡 δ → D = δ, f = 1 − δ, 1 m 이상 0, 정지 GT f 1, 모양·비유한 값 거부
  2 frame_rewards_lateral_v2: 11-24 frame_rewards_lateral 의 모든 키 비트 동일 + r_sel48 = r[:48] × f_spat
  3 scene_advantage_v2: 단계·A·Ahat·L_g 가 원 함수와 비트 동일, cls_target 만 cls_target(r_sel48) 로 바뀜. sel_spat_lat=False 면 전부 원 함수와 같음
  4 의도한 동작: temp 보상이 같은 두 모드 중 spat 경로가 GT 위인 모드가 L_cls 목표에서 e^{Δf/0.1} 배 더 무겁다
  5 spawn 작업자 score_job(2 작업자)이 같은 값
  6 Scorer.submit 이 tok → 배치 색인으로 맞는 spat 사본을 붙인다(같은 token 두 번이면 첫 색인)
  7 설정: v2 full_s0·b1_s0 와 11-24 의 차이 = sel_spat_lat 하나, 키 누락·C1·비 bool 거부
  8 (검토 A) 실제 forward_mb 경로(LateralV2Trainer → LateralTrainer → Trainer.forward_mb → 설치된 plan_bundle → _frame_list → submit):
    배치 색인마다 다른 spat 을 넣고 각 작업의 spat48 이 채점되는 프레임의 색인에서 왔는지, 중복 token·무효 첫 등장 포함, 끝난 뒤 상태가 비었는지
사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/grpo_lateral_v2/tests/test_lateral_v2_cpu.py
"""
import concurrent.futures as cf
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "grpo_lateral"))
sys.path.insert(0, str(HERE.parents[1] / "grpo"))
ROOT = HERE.parents[3]
import b2d_advantage as AD  # noqa: E402
import b2d_reward_lateral as RL  # noqa: E402
import b2d_reward_lateral_v2 as RL2  # noqa: E402

M, G = 4, 8


def straight(step=2.0):
    return np.stack([np.zeros(6), step * np.arange(1, 7)], -1)


def empty_scene():
    return np.zeros((0, 9), np.float32), np.zeros((0, 34), np.float32)


def scene_cands(rng, gt):
    mu48 = gt[None] + np.stack([rng.normal(0, 0.3, 48), np.zeros(48)], -1)[:, None, :]
    pol = mu48[:M].repeat(G, 0) + np.stack([rng.normal(0, 0.05, (M * G, 6)), np.zeros((M * G, 6))], -1)
    return mu48, np.concatenate([mu48, pol])


def t1_spat48():
    gt = straight()
    spat = np.repeat((gt * [1, 2])[None], 48, 0)               # 같은 직선 위 12 m 경로(GT 3 s 끝 너머는 끝 반직선)
    D, f = RL2.spat_lateral48(spat, gt, 1.0)
    assert np.abs(D).max() < 1e-12 and (f == 1).all(), D
    deltas = np.linspace(0, 1.5, 48)
    D, f = RL2.spat_lateral48(spat + np.stack([deltas, np.zeros(48)], -1)[:, None, :], gt, 1.0)
    assert np.allclose(D, deltas, atol=1e-12) and np.allclose(f, np.clip(1 - deltas, 0, 1), atol=1e-12), (D, f)
    still = np.array([[0, 0.1], [0, 0.2], [0, 0.3], [0, 0.3], [0, 0.3], [0, 0.3]], float)
    D, f = RL2.spat_lateral48(spat + [3.0, 0], still, 1.0)
    assert (f == 1).all() and (D == 0).all()
    for bad in (spat[:47], np.where(np.arange(48)[:, None, None] == 3, np.nan, spat)):
        try:
            RL2.spat_lateral48(bad, gt, 1.0); raise AssertionError("거부 안 함")
        except ValueError:
            pass
    print("1 spat_lateral48: 통과")


def t2_rewards():
    rng = np.random.default_rng(0)
    gt = straight()
    _, c = scene_cands(rng, gt)
    spat = (gt * [1, 2])[None] + np.stack([rng.uniform(-1.2, 1.2, 48), np.zeros(48)], -1)[:, None, :]
    a = RL.frame_rewards_lateral(c, gt, *empty_scene())
    b = RL2.frame_rewards_lateral_v2(c, gt, *empty_scene(), spat48=spat)
    for k, v in a.items():
        assert k in b and (np.array_equal(np.asarray(v), np.asarray(b[k]), equal_nan=True) if not np.isscalar(v) else v == b[k]), k
    assert np.array_equal(b["r_sel48"], b["r"][:48] * b["spat_lat_factor48"])
    assert set(b) - set(a) == {"spat_lat_mean48", "spat_lat_factor48", "r_sel48"}
    print("2 기존 키 비트 동일 + r_sel48: 통과")
    return c, gt, spat, b


def t3_advantage(c, gt, spat, out):
    import train_loop_lateral_v2 as V2
    mu48 = c[:48]
    ref = V2._ORIG_SCENE_ADV(out, M, G, mu48, gt, "Full")
    V2.LateralV2Scorer.sel_spat_lat = True
    new = V2.scene_advantage_v2(out, M, G, mu48, gt, "Full")
    for k in ("stage", "A", "Ahat", "r_policy"):
        assert np.array_equal(ref[k], new[k]), k
    assert (ref["Lg"] is None) == (new["Lg"] is None)
    assert np.allclose(new["cls_target"], AD.cls_target(out["r_sel48"]), atol=0) and not np.allclose(new["cls_target"], ref["cls_target"])
    # 단계 ③(L_g) 장면: 정책 표본 보상 전부 0 → L_g 도 같아야 한다
    o3 = dict(out, r=np.concatenate([out["r"][:48], np.zeros(M * G)]))
    r3a, r3b = V2._ORIG_SCENE_ADV(o3, M, G, mu48, gt, "Full"), V2.scene_advantage_v2(o3, M, G, mu48, gt, "Full")
    assert r3a["Lg"] is not None and r3a["Lg"]["q_star"] == r3b["Lg"]["q_star"] and np.array_equal(r3a["Lg"]["tau_star"], r3b["Lg"]["tau_star"])
    V2.LateralV2Scorer.sel_spat_lat = False
    off = V2.scene_advantage_v2(out, M, G, mu48, gt, "Full")
    assert np.array_equal(off["cls_target"], ref["cls_target"])
    try:
        V2.LateralV2Scorer.sel_spat_lat = True
        V2.scene_advantage_v2({k: v for k, v in out.items() if k != "r_sel48"}, M, G, mu48, gt, "Full")
        raise AssertionError("r_sel48 없음을 놓쳤다")
    except RuntimeError:
        pass
    print("3 scene_advantage_v2: 정책 쪽 비트 동일, cls_target 만 변경: 통과")


def t4_intent():
    gt = straight()
    mu48 = np.repeat(gt[None], 48, 0)                          # temp 48 모드가 모두 GT → r 동점 1
    c = np.concatenate([mu48, np.repeat(gt[None], M * G, 0)])
    spat = np.repeat((gt * [1, 2])[None], 48, 0).copy()
    spat[1] += [0.3, 0]                                        # 모드 1 만 조향 경로가 0.3 m 옆
    out = RL2.frame_rewards_lateral_v2(c, gt, *empty_scene(), spat48=spat)
    assert np.allclose(out["r"][:48], 1.0)
    t_old, t_new = AD.cls_target(out["r"][:48]), AD.cls_target(out["r_sel48"])
    assert np.allclose(t_old, 1 / 48)
    ratio = t_new[0] / t_new[1]
    assert abs(ratio - np.exp(0.3 / 0.1)) < 1e-9, ratio
    print(f"4 의도: temp 동점에서 조향 경로 0.3 m 옆 모드의 목표 가중 1/{ratio:.2f}: 통과")


def t5_spawn(c, gt, spat, ref):
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=2, mp_context=ctx, initializer=RL2._worker_init, initargs=(str(ROOT),)) as ex:
        b, a = empty_scene()
        fs = [dict(tok="a", cands=c, gt=gt, boxes=b, attr=a, spat48=spat), dict(tok="b", cands=c[:48], gt=gt, boxes=b, attr=a, spat48=spat)]
        res = {}
        for fu in [ex.submit(RL2.score_job, dict(key=(0, k), d0=1.0, prog_sym=True, frames=[f])) for k, f in enumerate(fs)]:
            res.update(fu.result()["out"])
    assert np.array_equal(res["a"]["r_sel48"], ref["r_sel48"]) and np.array_equal(res["a"]["r"], ref["r"])
    assert np.array_equal(res["b"]["r_sel48"], ref["r_sel48"])
    print("5 spawn 작업자: 통과")


def t6_submit():
    import train_loop_lateral_v2 as V2

    class FakeEx:
        def __init__(self):
            self.jobs = []

        def submit(self, fn, job):
            self.jobs.append(job)
            return None
    sc = object.__new__(V2.LateralV2Scorer)
    sc.ex, sc.workers, sc.d0, sc.prog_sym = FakeEx(), 3, 1.0, True
    spat = np.arange(4 * 48 * 6 * 2, dtype=np.float64).reshape(4, 48, 6, 2)
    V2.TLL._SPAT["spat"] = spat
    V2._CUR["tok2b"] = {"x": 0, "y": 2, "z": 3}
    sc.submit((0, 0), [dict(tok="y"), dict(tok="x"), dict(tok="z")])
    got = {f["tok"]: f["spat48"] for j in sc.ex.jobs for f in j["frames"]}
    assert all(np.array_equal(got[t], spat[b]) for t, b in V2._CUR["tok2b"].items())
    assert all(j["d0"] == 1.0 and j["prog_sym"] is True for j in sc.ex.jobs)
    V2._CUR.pop("tok2b"); V2.TLL._SPAT.pop("spat")
    try:
        sc.submit((0, 1), [dict(tok="x")]); raise AssertionError("사본 없음을 놓쳤다")
    except RuntimeError:
        pass
    # _frame_list 의 tok → 첫 색인(같은 token 중복)
    tr = object.__new__(V2.LateralV2Trainer)
    orig = V2.TL.Trainer._frame_list
    V2.TL.Trainer._frame_list = lambda self, data: [dict(b=0, tok="p", valid=True), dict(b=1, tok="q", valid=True), dict(b=2, tok="p", valid=True)]
    try:
        V2.TLL._SPAT["spat"] = spat[:3]
        tr._frame_list(None)
        assert V2._CUR["tok2b"] == {"p": 0, "q": 1}
        V2.TLL._SPAT["spat"] = spat
        try:
            tr._frame_list(None); raise AssertionError("배치 크기 불일치를 놓쳤다")
        except RuntimeError:
            pass
    finally:
        V2.TL.Trainer._frame_list = orig
        V2.TLL._SPAT.pop("spat", None); V2._CUR.pop("tok2b", None)
    print("6 submit·_frame_list 의 spat 붙이기: 통과")


def t7_config():
    from mmcv import Config
    import train_loop_lateral_v2 as V2
    os.chdir(ROOT)
    for r in ("full_s0", "b1_s0"):
        g = V2.load_grpo_lateral_v2(f"configs/b2d/v2_teacher/grpo_lateral_v2/{r}.py", [], False)
        o = V2.TLL.load_grpo_lateral(f"configs/b2d/v2_teacher/grpo_lateral/{r}.py", [], False)
        diff = {k for k in set(g) | set(o) if g.get(k) != o.get(k)}
        assert diff == {"sel_spat_lat"} and g["sel_spat_lat"] is True, diff
        assert o == {k: v for k, v in g.items() if k != "sel_spat_lat"}
    with tempfile.TemporaryDirectory() as td:
        for body in ('_base_ = ["%s/configs/b2d/v2_teacher/grpo_lateral/full_s0.py"]\n' % ROOT,
                     '_base_ = ["%s/configs/b2d/v2_teacher/grpo_lateral_v2/full_s0.py"]\ngrpo = dict(variant="C1")\n' % ROOT,
                     '_base_ = ["%s/configs/b2d/v2_teacher/grpo_lateral_v2/full_s0.py"]\ngrpo = dict(sel_spat_lat=1)\n' % ROOT):
            p = Path(td) / "c.py"; p.write_text(body)
            try:
                V2.load_grpo_lateral_v2(str(p), [], False); raise AssertionError(body)
            except SystemExit:
                pass
    _ = Config
    print("7 설정: 11-24 대비 차이 = sel_spat_lat 하나, 거부 규칙: 통과")


def t8_forward_mb():
    import types
    import torch
    import train_loop_lateral_v2 as V2
    TL, RO, PO = V2.TL, V2.TL.RO, V2.TL.PO
    os.chdir(ROOT)
    g = V2.load_grpo_lateral_v2("configs/b2d/v2_teacher/grpo_lateral_v2/full_s0.py", [], False)
    saved = (TL.Scorer, RO.plan_bundle, AD.scene_advantage, RO.to_device, RO.forward_heads, TL.Trainer._frame_list)
    V2.install(g)
    rng = np.random.default_rng(1)
    B = 4
    gts = [np.stack([np.full(6, 0.3 * b), 2.0 * np.arange(1, 7)], -1) for b in range(B)]
    try:
        for valid, toks in (([True] * 4, ["a", "b", "a", "c"]), ([False, True, True, True], ["a", "b", "a", "c"])):
            mu = torch.tensor(np.stack([gt[None] + rng.normal(0, .4, (48, 6, 2)) for gt in gts]), dtype=torch.float32)
            sel = torch.randn(B, 48)
            temp = torch.diff(torch.cat([torch.zeros(B, 48, 1, 2), mu], 2), dim=2).reshape(B, 48, 12)
            spat_c = torch.tensor(rng.normal(0, 1, (B, 48, 6, 2)).cumsum(2), dtype=torch.float32) + torch.arange(B).view(B, 1, 1, 1) * 100.
            spat = torch.diff(torch.cat([torch.zeros(B, 48, 1, 2), spat_c], 2), dim=2).reshape(B, 48, 12)
            pdec = types.SimpleNamespace(num_group=2, anchor_types=[RO.EVAL_TYPE, RO.SEL_TYPE])
            det = types.SimpleNamespace(head=types.SimpleNamespace(onedecoder_head=types.SimpleNamespace(plan_decoder=pdec)))
            outs = [None, None, None, dict(prediction=[torch.cat([temp, spat], 2)], classification=[torch.cat([sel[..., None]] * 2, 2)]), None]
            RO.to_device = lambda b, d: b
            RO.forward_heads = lambda det_, data, grad=True: (outs, data)
            TL.Trainer._frame_list = lambda self, data: [dict(b=b, tok=toks[b], gt=gts[b], valid=valid[b], boxes=np.zeros((0, 9)),
                                                              attr=np.zeros((0, 34))) for b in range(B)]
            captured = []

            class Ex:
                def submit(self, fn, job):
                    captured.append(job)
                    return None
            sc = object.__new__(V2.LateralV2Scorer); sc.ex = Ex(); sc.workers = 3
            tr = object.__new__(V2.LateralV2Trainer)
            tr.torch = types.SimpleNamespace(cuda=types.SimpleNamespace(max_memory_allocated=lambda: 0))
            tr.g = dict(g, lambda_bc=0); tr.M, tr.G = g["M"], g["G"]; tr.rl = True; tr.step = 0; tr.sig = PO.sigma_table(0.5)
            tr.scorer = sc; tr.det = det; tr.dev = "cpu"
            tr.stats = dict(dup_tokens=0, frames_bc_only=0, frames_rl=0, static_modes=0)
            pm = tr.forward_mb(0, None, 1)
            fr = {f["tok"]: f["b"] for f in pm["frames"]}
            sc_np = spat_c.double().numpy()
            n = 0
            for j in captured:
                for f in j["frames"]:
                    assert np.allclose(f["spat48"], sc_np[fr[f["tok"]]], atol=1e-4), (valid, f["tok"])
                    n += 1
            assert n == len(fr) == 3 and np.allclose(pm["spat_np"], sc_np, atol=1e-4)
            assert not V2._CUR and "spat" not in V2.TLL._SPAT
    finally:
        TL.Scorer, RO.plan_bundle, AD.scene_advantage, RO.to_device, RO.forward_heads, TL.Trainer._frame_list = saved
    print("8 실제 forward_mb 경로 spat 색인(중복·무효 첫 등장 포함): 통과")


def main():
    t1_spat48()
    c, gt, spat, out = t2_rewards()
    t3_advantage(c, gt, spat, out)
    t4_intent()
    t5_spawn(c, gt, spat, out)
    t6_submit()
    t7_config()
    t8_forward_mb()
    print("test_lateral_v2_cpu: 8/8 통과")


if __name__ == "__main__":
    main()
