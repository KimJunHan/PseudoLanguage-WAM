# 신규(2026-12-02): 행동 머리 CPU 단위 시험 — val 을 읽지 않는다(train 배열만).
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

W = os.path.join(ROOT, "results/nusc_action_head_20261202")


def vla_common():
    sys.path.insert(0, os.path.join(ROOT, "tools", "qwen3d_nusc"))
    sp = importlib.util.spec_from_file_location("vla_common", os.path.join(ROOT, "tools/vla_teacher/common.py"))
    m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m


def test_codebook_matches_teacher_grammar():
    V = vla_common(); spec = C.SPECS["nusc"]
    ref = V.ActionCodebook(spec["codebook"]); cb = C.Codebook(spec["codebook"], spec["K"])
    z = np.load(os.path.join(W, "act_s0_train.npz"))
    ev = np.where(z["ev"])[0][:300]
    for i in ev:
        t_ref, rec = ref.tokenize(z["gt"][i].astype(np.float64))
        assert list(cb.tokenize(z["gt"][i].astype(np.float64))) == t_ref == list(z["gt_tok"][i])
        assert np.allclose(cb.decode_batch(np.array([t_ref]))[0], ref.decode(t_ref)), "decode 불일치"
    assert (z["gt_tok"][~z["ev"]] == -1).all() and (z["gt_tok"][z["ev"]] >= 0).all()
    ade = np.sqrt(((cb.decode_batch(z["gt_tok"][z["ev"]]) - z["gt"][z["ev"]]) ** 2).sum(-1)).mean()
    assert ade < 0.03, ade
    print(f"코드북 = 교사 문법 코드북(토큰·복호 일치), train GT 토큰 복호 ADE {ade:.4f} m")


def test_weights():
    w = C.step_weights(6, (2, 4, 6)); v = np.random.rand(6)
    assert abs((v * w).sum() - C.cum_avg(v, (2, 4, 6))[-1]) < 1e-12 and abs(w.sum() - 1) < 1e-12
    w8 = C.step_weights(8, (2, 4, 6, 8)); v8 = np.random.rand(8)
    assert abs((v8 * w8).sum() - C.cum_avg(v8, (2, 4, 6, 8))[-1]) < 1e-12


def test_shuffle_no_same_scene():
    z = np.load(os.path.join(W, "act_s0_train.npz"))
    rows = C.shuffle_rows(z["scene"], z["trow"], seed=0)
    tsc = {r: s for r, s in zip(z["trow"], z["scene"])}
    assert all(tsc[r] != s for r, s in zip(rows, z["scene"])), "섞기 후 같은 장면 교사"


def test_model_gate_and_shapes():
    import torch
    torch.manual_seed(0)
    m = C.build_model("G", 33, 2041, 6, 8).eval()
    x0 = torch.randn(4, 16, 33); q = torch.randn(4, 16, 256); t1 = torch.randn(4, 8, 256); t2 = torch.randn(4, 8, 256)
    with torch.no_grad():
        a, b = m(x0, q, t1), m(x0, q, t2)
    assert a.shape == (4, 6, 2041) and torch.allclose(a, b), "게이트 0 에서 교사 무관이어야 함"
    m.train(); lo = m(x0, q, t1); lo.sum().backward()
    assert m.gate.grad is not None and m.gate.grad.abs() > 0, "게이트 기울기 없음"
    o = C.build_model("O", 33, 2041, 6, 8)
    assert not hasattr(o, "xa") and o(x0, q).shape == (4, 6, 2041)
    nG = sum(p.numel() for p in m.parameters()); nO = sum(p.numel() for p in o.parameters())
    print(f"파라미터 G {nG / 1e6:.2f} M, O {nO / 1e6:.2f} M")


def test_tiny_train_cpu():
    z = {k: v for k, v in np.load(os.path.join(W, "act_s0_train.npz")).items()}
    idx = np.where(z["ev"])[0][:512]
    import torch
    T = torch.as_tensor(np.load(os.path.join(W, "teacher_act.npz"))["T"])
    d = C.Data(z, "G", T, idx, "cpu")
    out, m = C.train_eval("G", C.SPECS["nusc"], d, idx, [(d, idx[:64])], 1e-3, 0.0, (1,), log=lambda s: None)
    assert out[1][0].shape == (64, 6) and out[1][0].max() < 2041


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
