# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 시험(CPU). SparseOneDecoderDNMapDiff(DN + 지도 정제기)의 구성·적재 규칙을 확인한다.
"""사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_mapdiff/test_dn_mapdiff_cpu.py [정제기 없는 1단계 체크포인트]
  C1 MRO = DNMapDiff → MapDiff → DN → SparseOneDecoder, DN 켜짐, DN 클래스(은행·표본기) 그대로
  C2 정제기 없는 언어 + DN 1단계 체크포인트를 mmcv load_checkpoint(strict=False, 러너 load_from 과 같은 경로)로 적재:
     fresh_init=True → 빠진 키 = 정제기 키 전부(그 밖 0), 남는 키 0, 정제기 밖 텐서 = 체크포인트 값(비트), 정제량 머리·게이트 0 유지
  C3 같은 체크포인트 + fresh_init=False → 멈춤(평가 안전장치 유지)
  C4 정제기 키 일부만 있는 체크포인트 → fresh_init=True 여도 멈춤
  C5 정제기 키가 다 있는 체크포인트(재개 경로) → 정상 적재, fresh_init 미사용, 정제기 값 = 체크포인트 값
  C6 2단계 처리 config(SparseOneDecoderMapDiff) 에 정제기 없는 체크포인트 → 멈춤
  C7 대조 C 미세 조정 모델의 state_dict 키 = 처리 T − 정제기 키(나머지 키·모양 같음)"""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.getcwd())
import tools.det_dn_register  # noqa: F401,E402
import tools.map_diffusion_dn_register  # noqa: F401,E402
import tools.plan_diffusion_map_register  # noqa: F401,E402
import tools.map_diffusion_register  # noqa: F401,E402


def build_model(cfg_path, G=1):
    """tools/verify_dn/test_dn_gate.build_model 과 같되, 사전 학습 가중치 적재(init_cfg Pretrained)를 모두 끈다(어차피 체크포인트로 덮음)."""
    from mmcv import Config
    from mmdet.models import build_detector
    import importlib
    cfg = Config.fromfile(cfg_path)
    importlib.import_module("projects.mmdet3d_plugin")
    cfg.model.head.onedecoder_head.num_stream_groups = G

    def strip(d):
        if isinstance(d, dict):
            if isinstance(d.get("init_cfg"), dict) and d["init_cfg"].get("type") == "Pretrained":
                d["init_cfg"] = None
            if "pretrained" in d and isinstance(d["pretrained"], str):
                d["pretrained"] = None
            for v in d.values():
                strip(v)
        elif isinstance(d, list):
            for v in d:
                strip(v)
    strip(cfg.model)
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    model.init_weights()
    return cfg, model

from mmcv.runner import load_checkpoint  # noqa: E402

M = "configs/nuscenes/dn_final/lang_mapdiff"
CK = sys.argv[1] if len(sys.argv) > 1 else "results/hipad_nusc_dnfinal_lang_stage1_ddp2/latest.pth"
FAIL = []


def check(name, ok, msg=""):
    print(("PASS " if ok else "FAIL ") + name + (f" — {msg}" if msg else ""), flush=True)
    if not ok:
        FAIL.append(name)


def raises(fn):
    try:
        fn()
    except RuntimeError as e:
        return str(e)[:120]
    return None


def main():
    torch.manual_seed(0)
    _, mt = build_model(f"{M}/stage1/ft_refiner_ddp1.py", G=1)
    _, mc = build_model(f"{M}/stage1/ft_control_ddp1.py", G=1)
    h = mt.head.onedecoder_head
    names = [c.__name__ for c in type(h).__mro__[:4]]
    check("C1 MRO", names == ["SparseOneDecoderDNMapDiff", "SparseOneDecoderMapDiff", "SparseOneDecoderDN", "SparseOneDecoder"], str(names))
    check("C1 DN 켜짐·DN 은행/표본기", h.dn_enabled and type(h.det_instance_bank).__name__ == "DNInstanceBank"
          and type(h.det_sampler).__name__ == "SparseBox3DTargetDN" and h.map_refiner_fresh_init)
    st = torch.load(CK, map_location="cpu", weights_only=False)["state_dict"]
    check("C2 체크포인트에 정제기 키 없음", not any("map_refiner" in k for k in st), CK)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "ck.pth"); torch.save({"state_dict": st}, p)
        miss = {}
        import mmcv.runner.checkpoint as C
        orig = C.load_state_dict

        def spy(module, state_dict, strict=False, logger=None):
            # load_checkpoint 안의 load_state_dict 를 감싸 missing/unexpected 를 얻는다(동작 같음)
            mk, uk = [], []
            r = module.load_state_dict(state_dict, strict=False)
            mk, uk = list(r.missing_keys), list(r.unexpected_keys)
            miss["m"], miss["u"] = mk, uk
        C.load_state_dict = spy
        try:
            load_checkpoint(mt, p, map_location="cpu", strict=False)
        finally:
            C.load_state_dict = orig
        ref_keys = {k for k in mt.state_dict() if ".map_refiner." in k}
        check("C2 빠진 키 = 정제기 키 전부", set(miss["m"]) == ref_keys and len(ref_keys) > 0, f"빠짐 {len(miss['m'])}, 정제기 {len(ref_keys)}")
        check("C2 남는 키 없음", not miss["u"], str(miss["u"][:5]))
        check("C2 fresh_init 사용 표시", h.fresh_init_used)
        sd = mt.state_dict()
        check("C2 정제기 밖 텐서 = 체크포인트(비트)", all(torch.equal(sd[k], st[k]) for k in st))
        R = h.map_refiner
        check("C2 정제량 머리·언어 게이트 0 유지",
              all(float(x[-1].weight.abs().sum() + x[-1].bias.abs().sum()) == 0 for x in R.delta_heads)
              and all(float(l.gate.abs().sum()) == 0 for l in R.layers))
        h.map_refiner_fresh_init = False
        e = raises(lambda: mt.load_state_dict(st, strict=False))
        check("C3 fresh_init=False 면 멈춤", e is not None, e or "")
        h.map_refiner_fresh_init = True
        full = mt.state_dict()
        part = {k: v for k, v in full.items() if not (".map_refiner." in k and hash(k) % 2)}
        part.update({k: v for k, v in full.items() if ".map_refiner." in k and k.endswith("gate")})
        e = raises(lambda: mt.load_state_dict(part, strict=False))
        check("C4 정제기 키 일부만 → 멈춤", e is not None, e or "")
        with torch.no_grad():
            for x in R.delta_heads:
                x[-1].bias.fill_(0.25)
        full = {k: v.clone() for k, v in mt.state_dict().items()}
        with torch.no_grad():
            for x in R.delta_heads:
                x[-1].bias.zero_()
        h.fresh_init_used = False
        r = mt.load_state_dict(full, strict=False)
        check("C5 재개 경로(정제기 키 다 있음) 정상", not r.missing_keys and not r.unexpected_keys and not h.fresh_init_used
              and all(float(x[-1].bias.mean()) == 0.25 for x in R.delta_heads))
    _, m2 = build_model(f"{M}/stage2/train_refiner_ddp1.py", G=1)
    e = raises(lambda: m2.load_state_dict(st, strict=False))
    check("C6 2단계 처리 config + 정제기 없는 체크포인트 → 멈춤", e is not None, e or "")
    kt, kc = mt.state_dict(), mc.state_dict()
    check("C7 대조 키 = 처리 − 정제기 키, 모양 같음",
          set(kc) == {k for k in kt if ".map_refiner." not in k} and all(kc[k].shape == kt[k].shape for k in kc))
    n_ref = sum(p.numel() for p in h.map_refiner.parameters())
    print(f"정제기 매개변수 {n_ref / 1e6:.2f} M")
    print("\n실패:", FAIL if FAIL else "없음")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
