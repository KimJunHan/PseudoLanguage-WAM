# 수정(2026-11-30): 사용자 승인 "설계+학습 기동 승인"(11-30) — 새 파일. tools/verify_mapdiff/test_map_diffusion_gpu.py(관문 GPU 시험)를
#   DN + 정제기(SparseOneDecoderDNMapDiff, 처리 T 미세 조정 config) 대 DN 만(대조 C config)으로 옮긴 것. 판정 내용은 같다:
#   G1 학습 모드 3 연속 프레임(배치 2, 드롭아웃 0, 결정적 DAF): 정합 쿼리 출력·주 손실·DN 손실 비트 동일(정제기 손실 키만 더 있음),
#      정제기 손실 6 키 유한·기울기 흐름. G2 평가: 정제 전 값 = 부모 마지막 층(비트), 검출 비트 동일, 교사 토큰 의존(on).
#   두 모델 모두 실제 시작 가중치(언어 + DN 1단계 최종 EMA, 인자 1)를 mmcv load_checkpoint 로 적재(T 는 fresh_init 경로)한 뒤 비교한다.
#   사용: CUDA_VISIBLE_DEVICES=<g> HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/verify_mapdiff/test_dn_mapdiff_gpu.py <ckpt>
import copy
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import tools.det_dn_register  # noqa: F401,E402
import tools.map_diffusion_dn_register  # noqa: F401,E402
from tools.verify_dn.test_dn_gate import zero_dropout, batches  # noqa: E402
from tools.verify_mapdiff.test_dn_mapdiff_cpu import build_model  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402

CFG_L = "configs/nuscenes/dn_final/lang_mapdiff/stage1/ft_refiner_ddp1.py"
CFG_OFF = "configs/nuscenes/dn_final/lang_mapdiff/stage1/ft_control_ddp1.py"
FAIL = []


def check(name, ok, msg=""):
    print(("PASS " if ok else "FAIL ") + name + (f" — {msg}" if msg else ""), flush=True)
    if not ok:
        FAIL.append(name)


def reset(head):
    for b in ("det", "map", "ego", "plan"):
        getattr(head, f"{b}_instance_bank").reset()


def run_train(model, data_list, backward=False):
    from mmcv.parallel import scatter
    head = model.head.onedecoder_head
    reset(head)
    cap = {}
    h = head.register_forward_hook(lambda m, i, o: cap.__setitem__("o", o))
    res = []
    for d in data_list:
        data = scatter(copy.deepcopy(d), [0])[0]
        torch.manual_seed(123); np.random.seed(123); random.seed(123)
        losses = model.forward_train(**data)
        o = cap["o"]
        r = dict(losses={k: v.detach().clone() for k, v in losses.items() if torch.is_tensor(v)},
                 det_cls=[x.detach().clone() for x in o[0]["classification"]],
                 det_pred=[x.detach().clone() for x in o[0]["prediction"]],
                 map_pred=[x.detach().clone() for x in o[1]["prediction"]],
                 map_cls=[x.detach().clone() for x in o[1]["classification"]],
                 plan=[x.detach().clone() for x in o[3]["prediction"]])
        if backward:
            tot = sum(v for k, v in losses.items() if torch.is_tensor(v) and v.requires_grad and "loss" in k)
            tot.backward()
            g = {n: p.grad for n, p in model.named_parameters() if "map_refiner" in n}
            r["ref_grad_finite"] = all(x is None or torch.isfinite(x).all() for x in g.values())
            r["ref_grad_nonzero"] = sum(int(x is not None and x.abs().sum() > 0) for x in g.values())
            r["ref_grad_total"] = len(g)
            gg = [p.grad for n, p in model.named_parameters() if n.endswith(".gate") and "map_refiner" in n]
            r["gate_grad"] = [float(x.abs().sum()) if x is not None else 0.0 for x in gg]
        model.zero_grad(set_to_none=True)
        res.append(r)
    h.remove()
    return res


def main():
    os.environ.setdefault("HIPAD_DAF_DETERMINISTIC", "1")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg, ml = build_model(CFG_L, G=1)
    _, mo = build_model(CFG_OFF, G=1)
    load_checkpoint(ml, sys.argv[1], map_location="cpu", strict=False)
    load_checkpoint(mo, sys.argv[1], map_location="cpu", strict=False)
    check("시작 가중치 적재: T 는 fresh_init 경로", ml.head.onedecoder_head.fresh_init_used)
    sl, so = ml.state_dict(), mo.state_dict()
    check("시작 가중치 적재: 정제기 밖 텐서 T = C(비트)", set(so) == {k for k in sl if ".map_refiner." not in k}
          and all(torch.equal(sl[k], so[k]) for k in so))
    ref0 = ml.head.onedecoder_head.map_refiner
    check("초기화: 디코더 전체 init_weights 뒤 정제량 머리·언어 게이트 모두 0",
          all(float(h[-1].weight.abs().sum() + h[-1].bias.abs().sum()) == 0 for h in ref0.delta_heads)
          and all(float(l.gate.abs().sum()) == 0 for l in ref0.layers))
    # 수정(검토 MUST-1): 0 초기화 상태에서는 기울기가 정제량 머리 마지막 층에만 생긴다 → 흔든 뒤 기울기 흐름을 본다(정합 쿼리 비교에는 영향 없음)
    with torch.no_grad():
        for h in ref0.delta_heads:
            h[-1].weight.normal_(0, 0.02); h[-1].bias.normal_(0, 0.02)
        for l in ref0.layers:
            l.gate.fill_(0.5)
    ml.cuda().train(); mo.cuda().train()
    print("드롭아웃 0:", zero_dropout(ml), zero_dropout(mo))
    data = batches(cfg)
    torch.cuda.reset_peak_memory_stats()
    a = run_train(ml, data, backward=True)
    b = run_train(mo, data)
    a2 = run_train(ml, data)
    for f, (x, y) in enumerate(zip(a, b)):
        same = all(torch.equal(p, q) for k in ("det_cls", "det_pred", "map_pred", "map_cls", "plan") for p, q in zip(x[k], y[k]))
        check(f"G1 프레임{f} 정합 쿼리 출력 정제기 켬=부모(비트)", same)
        km = {k for k in x["losses"] if not k.startswith("map_refine_loss")}
        check(f"G1 프레임{f} DN 손실 키 있음", any("_dn_" in k for k in km), str(sorted(k for k in km if "_dn_" in k)[:3]))
        check(f"G1 프레임{f} 주 손실 키 같음", km == set(y["losses"]), str(km ^ set(y["losses"])))
        check(f"G1 프레임{f} 주 손실 비트 동일", all(torch.equal(x["losses"][k], y["losses"][k]) for k in km & set(y["losses"])))
        rl = {k: float(v) for k, v in x["losses"].items() if k.startswith("map_refine_loss")}
        check(f"G1 프레임{f} 정제기 손실 6 키·유한", len(rl) == 6 and all(np.isfinite(v) for v in rl.values()),
              " ".join(f"{k.replace('map_refine_loss_', '')}={v:.3f}" for k, v in sorted(rl.items())))
        check(f"G1 프레임{f} 정제기 기울기 유한, 0 아닌 텐서 {x['ref_grad_nonzero']}/{x['ref_grad_total']}",
              x["ref_grad_finite"] and x["ref_grad_nonzero"] > 0.5 * x["ref_grad_total"])
        check(f"G1 프레임{f} 언어 게이트 기울기 0 아님 {['%.2e' % g for g in x['gate_grad']]}", all(g > 0 for g in x["gate_grad"]))
        check(f"G1 프레임{f} 같은 입력 재실행 정제기 손실 비트 동일(결정성)",
              all(torch.equal(x["losses"][k], a2[f]["losses"][k]) for k in x["losses"]))
    print(f"   최대 메모리(배치 2, 학습) {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")

    # G2 평가
    from mmcv.parallel import scatter
    ref = ml.head.onedecoder_head.map_refiner
    with torch.no_grad():
        for h in ref.delta_heads:
            h[-1].weight.normal_(0, 0.02); h[-1].bias.normal_(0, 0.02)
        for l in ref.layers:
            l.gate.fill_(0.5)
    ml.eval(); mo.eval()
    hl, ho = ml.head.onedecoder_head, mo.head.onedecoder_head
    reset(hl); reset(ho)
    cap = {}
    k1 = hl.register_forward_hook(lambda m, i, o: cap.__setitem__("l", o))
    k2 = ho.register_forward_hook(lambda m, i, o: cap.__setitem__("o", o))
    for f, d in enumerate(data):
        dd = scatter(copy.deepcopy(d), [0])[0]
        img, metas = dd.pop("img"), dd
        with torch.no_grad():
            fl = ml.extract_feat(img)                       # simple_test 와 같은 순서
            metas = ml._maybe_load_qwen_cache(ml._maybe_extract_bev(metas))
            ol = hl(img, fl, metas)
            oo = ho(img, fl, metas)
            check(f"G2 프레임{f} 정제 전 값 = 부모 마지막 층(비트)", torch.equal(ol[1]["prediction_unrefined"], oo[1]["prediction"][-1]))
            check(f"G2 프레임{f} 1~5 층·검출 비트 동일", all(torch.equal(p, q) for p, q in zip(ol[1]["prediction"][:-1], oo[1]["prediction"][:-1]))
                  and all(torch.equal(p, q) for p, q in zip(ol[0]["prediction"], oo[0]["prediction"])))
            dlt = (ol[1]["prediction"][-1] - oo[1]["prediction"][-1]).abs()
            check(f"G2 프레임{f} 정제 값 ≠ 정제 전(평균 이동 {float(dlt.mean()):.3f} m)", float(dlt.max()) > 0)
            m2 = dict(metas, qwen_hidden=torch.randn_like(metas["qwen_hidden"]))
            cls = ol[1]["classification"][-1].argmax(-1)
            r_on = ref.sample(ol[1]["prediction_unrefined"], cls, fl, metas)
            r_on2 = ref.sample(ol[1]["prediction_unrefined"], cls, fl, m2)
            check(f"G2 프레임{f} on: 교사 토큰 바꾸면 정제 값 바뀜", float((r_on - r_on2).abs().max()) > 1e-4)
            ref.teacher_mode = "mask"
            r_m, r_m2 = ref.sample(ol[1]["prediction_unrefined"], cls, fl, metas), ref.sample(ol[1]["prediction_unrefined"], cls, fl, m2)
            ref.teacher_mode = "on"
            check(f"G2 프레임{f} mask: 교사 토큰 바꿔도 정제 값 같음", torch.equal(r_m, r_m2))
    k1.remove(); k2.remove()
    print("\n실패:", FAIL if FAIL else "없음")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
