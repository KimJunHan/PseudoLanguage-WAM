# 신규(2026-12-02): 행동 머리 v2 B2D CPU 단위 시험 — val 을 읽지 않는다(train 배열·교사 파일만). ACTION_TEST_W 로 시험 폴더 지정(기본 산출 폴더).
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
W = os.environ.get("ACTION_TEST_W", os.path.join(ROOT, "results/b2d_action_head_20261202"))
os.environ.update(ACTION_DS="b2d", ACTION_W=W, ACTION_DEVICE="cpu")
import common as C  # noqa: E402
import v2  # noqa: E402

SPEC = C.SPECS["b2d"]


def tr():
    return dict(np.load(os.path.join(W, "act_s0_train.npz")))


def test_codebook_matches_teacher_grammar():
    """gen_teacher_gt_b2d.py 의 CB(= tools/vla_teacher/common.ActionCodebook 를 B2D K 로) 와 토큰·복호 일치"""
    sys.path.insert(0, os.path.join(ROOT, "tools", "qwen3d_nusc"))
    sp = importlib.util.spec_from_file_location("vla_common", os.path.join(ROOT, "tools/vla_teacher/common.py"))
    V = importlib.util.module_from_spec(sp); sp.loader.exec_module(V)

    class CB(V.ActionCodebook):
        def __init__(self, path):
            z = np.load(path); self.book = np.asarray(z["codebook"], np.float64); self.K = len(self.book)
    ref = CB(SPEC["codebook"]); cb = C.Codebook(SPEC["codebook"], SPEC["K"])
    z = tr(); ev = np.where(z["ev"])[0][:300]
    for i in ev:
        t_ref, _ = ref.tokenize(z["gt"][i].astype(np.float64))
        assert list(cb.tokenize(z["gt"][i].astype(np.float64))) == t_ref == list(z["gt_tok"][i])
        assert np.allclose(cb.decode_batch(np.array([t_ref]))[0], ref.decode(t_ref))
    assert (z["gt_tok"][~z["ev"]] == -1).all() and (z["gt_tok"][z["ev"]] >= 0).all()
    ade = np.sqrt(((cb.decode_batch(z["gt_tok"][z["ev"]]) - z["gt"][z["ev"]]) ** 2).sum(-1)).mean()
    assert ade < 0.05, ade
    print(f"코드북 = 교사 문법 코드북(K {cb.K}), train 정답 토큰 복호 ADE {ade:.4f} m")


def test_v2_fields():
    z = tr(); n, M = z["feat"].shape[:2]; ar = np.arange(n)
    assert z["X0"].shape == (n, M, int(z["X0_v1_dim"]) + 3) and np.isfinite(z["X0"]).all()
    assert (z["X0"][ar, z["sel_dep"], -1] == 1).all() and (z["X0"][..., -1].sum(1) == 1).all(), "앵커 선택 표시 ≠ 배포 선택"
    assert np.array_equal(z["plan_anchor"], z["plan_dep"]) and np.array_equal(z["plan_dep"], z["reg"][ar, 2, z["sel_dep"]])
    ev = z["ev"]
    assert (z["rho"][~ev] == 0).all() and np.abs(z["rho"]).max() <= v2.RHO_MAX + 1e-7
    cb = C.Codebook(SPEC["codebook"], SPEC["K"])
    d = np.sqrt(((v2.decode_v2(cb.book, z["gt_tok"][ev], z["rho"][ev]) - z["gt"][ev]) ** 2).sum(-1)).mean()
    d0 = np.sqrt(((v2.decode_v2(cb.book, z["gt_tok"][ev]) - z["gt"][ev]) ** 2).sum(-1)).mean()
    assert d < d0, (d, d0)
    print(f"v2 정답 바닥(train) ADE forward_stop {d0:.4f} → +ρ* {d:.4f} m, M {M}, X0 {z['X0'].shape[-1]}")


def test_teacher_rows():
    z = tr(); t = np.load(os.path.join(W, "teacher_act.npz"))
    assert np.array_equal(t["tokens"][z["trow"]], z["tokens"]) and (t["split"][z["trow"]] == 0).all()
    assert t["T"].shape[1:] == (SPEC["n_teacher"], 256) and np.isfinite(t["T"].astype(np.float32)).all()
    assert t["emitted"].max() < SPEC["K"]


def test_shuffle_no_same_scene():
    z = tr(); rows = C.shuffle_rows(z["scene"], z["trow"], seed=0)
    tsc = {r: s for r, s in zip(z["trow"], z["scene"])}
    assert all(tsc[r] != s for r, s in zip(rows, z["scene"])), "섞기 후 같은 경로 clip 교사"
    f = np.array([C.fold_of(c) for c in z["scene"]])
    assert 0.3 < f.mean() < 0.7, f.mean()


def test_model_gate_and_shapes():
    import torch
    z = tr(); d0 = z["X0"].shape[-1]; M = z["feat"].shape[1]
    torch.manual_seed(0)
    m = v2.build_model_v2("G", d0, SPEC["K"], SPEC["T"], SPEC["n_teacher"]).eval()
    x0 = torch.randn(4, M, d0); q = torch.randn(4, M, 256); t1 = torch.randn(4, 8, 256); t2 = torch.randn(4, 8, 256)
    with torch.no_grad():
        (a, ra), (b, rb) = m(x0, q, t1), m(x0, q, t2)
    assert a.shape == (4, 6, SPEC["K"]) and ra.shape == (4, 6, 2) and torch.allclose(a, b) and (ra == 0).all()
    o = v2.build_model_v2("O", d0, SPEC["K"], SPEC["T"], SPEC["n_teacher"])
    assert not hasattr(o.b, "xa") and o(x0, q)[0].shape == (4, 6, SPEC["K"])


def test_tiny_train_cpu():
    import torch
    import head_v2 as H
    z = tr(); idx = np.where(z["ev"])[0][:512]
    T = torch.as_tensor(np.load(os.path.join(W, "teacher_act.npz"))["T"])
    d = H.DataV2(z, "G", T, idx, "cpu")
    out, m = H.train_eval("G", d, idx, [(d, idx[:64])], 1e-3, 0.0, (1,), seed=1)
    p, r = out[1][0]
    assert p.shape == (64, 6) and p.max() < SPEC["K"] and r.shape == (64, 6, 2)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k, flush=True)
