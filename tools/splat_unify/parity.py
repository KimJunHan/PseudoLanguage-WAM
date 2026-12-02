# 신규(2026-12-02): 사용자 결정(12-02) splat 재채점 세 데이터셋 통일 — 공유 구현의 비트 동일성 검사(CPU 전용, 기존 기록만 읽음).
"""검사
  nusc   : nuScenes 배포 기록(results/nusc_teacher_rerank_20261201/dump_s{s}_{split}/dump.pt, 배포 splat cfg_options 그대로)에서
           표본마다 원 SparsePlanDecoder.rescore_splat(배포 σ_v·λ) vs 공유 splat_occupancy·splat_score → P·점수 torch.equal,
           선택 일치, 그리고 기존 prep(prep_s{s}_{split}.npz) 의 PS·sel_dep 와 비트 일치. 표본 수 전부.
  navsim : NAVSIM 덤프 입력(tools/navsim_teacher_rerank/prep.py splat_box 와 같은 변환)으로 원 메서드 vs 공유 함수 P 비트 비교,
           기존 prep_s{s}_{split}.npz PS 와 비트 비교(앞 --n_navsim token).
  select : 무작위 입력으로 하위 클래스 SparsePlanDecoderSplatUnified.select vs 원 SparsePlanDecoder(rescore_mode='splat').select
           (nuScenes·NAVSIM config, cand = refer) 비트 동일, B2D config 에서는 (i) 검출 없음 → 원본(box) 선택과 동일
           (ii) 모드 번호 = temp_2hz splat 점수 argmax 가 모든 묶음에 적용 (iii) 정지 게이트 rescore_speed = 원본 box 와 동일.
출력: results/splat_unify_20261202/parity.json
사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/splat_unify/parity.py [--n_navsim 2048] [--nusc_splits val,train]
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "splat_unify_20261202")
CFG = dict(nusc="configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py",
           navsim="configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py",
           b2d="configs/b2d/v2_teacher/stage2/test_e3_nuim.py")


def build(cfg, **upd):
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    c = dict(cfg.model.head.onedecoder_head.plan_decoder); c.update(upd)
    return build_from_cfg(c, BBOX_CODERS)


def shared_kwargs(pd, sv):
    import importlib
    sh = importlib.import_module(_base() + ".models.common.splat_rescore_shared")
    return sh, dict(ego_size=pd.ego_size, ego_start_yaw=pd.ego_start_yaw, ego_offset=pd.rescore_ego_offset, dt=0.5, sigma_v=sv)


def _base():
    return "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) else "projects.mmdet3d_plugin"


def check_nusc(cfgs, splits):
    import torch
    res = {}
    for s in (0, 1, 2):
        for sp in splits:
            d = torch.load(f"results/nusc_teacher_rerank_20261201/dump_s{s}_{sp}/dump.pt", map_location="cpu", weights_only=False)
            o = d["cfg_options"]
            sv = float(o["model.head.onedecoder_head.plan_decoder.splat_sigma_v"]); lam = float(o["model.head.onedecoder_head.plan_decoder.splat_penalty"])
            pd = build(cfgs["nusc"], rescore_mode="box")
            sh, kw = shared_kwargs(pd, sv)
            pz = np.load(f"results/nusc_teacher_rerank_20261201/prep_s{s}_{sp}.npz")
            n_bad_P = n_bad_s = n_bad_sel = n_bad_prep = 0; n_rescored = 0
            with torch.no_grad():
                for k, smp in enumerate(d["samples"]):
                    cls = smp["cls"][None].float().clone(); reg = smp["reg"][None].float()
                    if smp["conf"].numel():
                        n_rescored += 1
                        c0, _ = pd.rescore_splat(cls.clone(), reg, smp["mcls"][None], smp["mreg"][None], smp["anchors"][None], smp["conf"][None],
                                                 sigma_v=sv, penalty=lam)
                        P0 = pd._splat_last_P
                        Pm, _ = sh.splat_occupancy(reg, smp["mcls"][None], smp["mreg"][None], smp["anchors"][None], smp["conf"][None], **kw)
                        c1 = sh.splat_score(cls.clone(), Pm, lam)
                        n_bad_P += int(not torch.equal(P0, Pm)); n_bad_s += int(not torch.equal(c0, c1))
                        sel1 = int(c1[0].argmax()); n_bad_sel += int(sel1 != int(c0[0].argmax()))
                        n_bad_prep += int(not (np.array_equal(Pm[0].numpy(), pz["PS"][k]) and sel1 == int(pz["sel_dep"][k])))
                    else:
                        n_bad_prep += int(int(smp["cls"].argmax()) != int(pz["sel_dep"][k]))
            r = dict(n=len(d["samples"]), n_rescored=n_rescored, sigma_v=sv, penalty=lam, P_not_bitequal=n_bad_P, score_not_bitequal=n_bad_s,
                     sel_differs=n_bad_sel, prep_PS_or_sel_differs=n_bad_prep)
            res[f"s{s}_{sp}"] = r
            print(f"[nusc s{s} {sp}] {r}", flush=True)
    return res


def check_navsim(cfgs, n_tok):
    import torch
    sys.path.insert(0, os.path.join(ROOT, "tools", "navsim_teacher_rerank"))
    sys.path.insert(0, os.path.join(ROOT, "tools", "navsim", "epdms90"))
    import prep as NP   # tools/navsim_teacher_rerank/prep.py (읽기만)
    pd = build(cfgs["navsim"], rescore_mode="box")
    sh, kw = shared_kwargs(pd, 0.0)

    class Proxy:   # splat_box 가 부르는 두 메서드: rescore(원본 그대로), rescore_splat(공유 함수)
        def rescore(self, *a, **k):
            return pd.rescore(*a, **k)

        def rescore_splat(self, plan_cls, plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, sigma_v, penalty):
            Pm, _ = sh.splat_occupancy(plan_reg, motion_cls, motion_reg, det_anchors, det_confidence, **dict(kw, sigma_v=sigma_v))
            self._splat_last_P = Pm
            return sh.splat_score(plan_cls, Pm, penalty), None

    res = {}
    for s in (0, 1, 2):
        for sp in ("navtest", "navhard"):
            f = f"results/navsim_teacher_rerank_20261202/prep_s{s}_{sp}.npz"
            if not os.path.exists(f):
                res[f"s{s}_{sp}"] = "prep 없음"; continue
            d, A = NP.load_split(s, sp)
            n = min(n_tok, len(d["tokens"]))
            PS = np.load(f)["PS"][:n]
            P0 = np.zeros((n, 16), np.float32); P1 = np.zeros((n, 16), np.float32); px = Proxy()
            for a0 in range(0, n, 256):
                sl = slice(a0, min(n, a0 + 256))
                P0[sl], _ = NP.splat_box(pd, A, sl)
                P1[sl], _ = NP.splat_box(px, A, sl)
            r = dict(n=n, orig_vs_shared_not_bitequal_tokens=int((P0 != P1).any(1).sum()), prep_vs_shared_not_bitequal_tokens=int((PS != P1).any(1).sum()))
            res[f"s{s}_{sp}"] = r
            print(f"[navsim s{s} {sp}] {r}", flush=True)
    return res


def fake_outputs(g, bs, A, K, Tm, n_plan, num_group, T, seed):
    import torch
    torch.manual_seed(seed)
    an = torch.zeros(bs, A, 11)
    an[..., :2] = torch.randn(bs, A, 2) * 8
    an[..., 3:6] = torch.log(torch.tensor([1.8, 4.5, 1.6])) + 0.1 * torch.randn(bs, A, 3)
    yaw = torch.rand(bs, A) * 6.28
    an[..., 6], an[..., 7] = torch.sin(yaw), torch.cos(yaw)
    det = dict(prediction=[an], classification=[torch.randn(bs, A, 10) * 2])
    mot = dict(prediction=[torch.randn(bs, A, K, Tm, 2) * 0.6], classification=[torch.randn(bs, A, K)])
    plan = dict(prediction=[torch.randn(bs, n_plan, num_group * T * 2) * 0.8 + 0.3], classification=[torch.randn(bs, n_plan, num_group)])
    return det, mot, plan


def check_select(cfgs):
    import torch
    reg = __import__("tools.splat_unify_register_20261202", fromlist=["x"])
    res = {}
    # (A) nuScenes·NAVSIM: 하위 클래스 = 원본 splat 모드(비트)
    for name in ("nusc", "navsim"):
        c = cfgs[name]; pdc = c.model.head.onedecoder_head.plan_decoder
        T, ncmd, M = pdc.ego_fut_ts, pdc.ego_fut_cmd, pdc.ego_fut_mode
        bad = 0
        for seed in range(20):
            det, mot, plan = fake_outputs(None, 2, 40, 6, max(T, 6), ncmd * M, 1, T, seed)
            data = dict(gt_ego_fut_cmd=torch.nn.functional.one_hot(torch.randint(0, ncmd, (2,)), ncmd).float())
            ego = dict(status=[torch.zeros(2, 1, 10)])
            o0 = build(c, rescore_mode="splat", splat_sigma_v=0.0, splat_penalty=1.0).decode(ego, det, mot, copy.deepcopy(plan), data)
            o1 = build(c, type="SparsePlanDecoderSplatUnified", splat_sigma_v=0.0, splat_penalty=1.0).decode(ego, det, mot, copy.deepcopy(plan), data)
            for a, b in zip(o0, o1):
                bad += int(any(not torch.equal(a[k], b[k]) for k in a))
        res[f"{name}_subclass_vs_orig_splat_decode_not_bitequal"] = bad
    # (B) B2D
    c = cfgs["b2d"]; pdc = c.model.head.onedecoder_head.plan_decoder
    T, M, G = pdc.ego_fut_ts, pdc.ego_fut_mode, len(pdc.anchor_types)
    types = [tuple(a) for a in pdc.anchor_types]
    i_t2, i_s2 = types.index(("temp", "2hz")), types.index(("spat", "2m"))
    n_nodet_bad = n_rule_bad = n_gate_bad = n_changed = 0; n_case = 0
    for seed in range(30):
        det, mot, plan = fake_outputs(None, 1, 40, 6, 6, M, G, T, 100 + seed)
        cl = plan["classification"][0]
        # temp·spat 묶음 cls 는 같은 plan_cls_branch 출력(plan_refine.py) — 실제 구조를 재현
        for i, t in enumerate(types):
            if t[0] in ("temp", "spat"):
                cl[..., i] = cl[..., i_s2]
        data = dict(gt_ego_fut_cmd=torch.ones(1, 1))
        ego = dict(status=[torch.full((1, 1, 10), float(seed % 5))])
        sub = build(c, type="SparsePlanDecoderSplatUnified", splat_sigma_v=0.0, splat_penalty=1.0)
        org = build(c)
        # (i) 검출 없음 → 재채점 없음 → 원본과 같아야 함
        nod = dict(prediction=[], classification=[])
        a = org.decode(ego, nod, mot, copy.deepcopy(plan), data)[0]; b = sub.decode(ego, nod, mot, copy.deepcopy(plan), data)[0]
        n_nodet_bad += int(any(not torch.equal(a[k], b[k]) for k in a))
        # (ii) 규칙: 모드 = argmax(splat 점수 on temp_2hz), 모든 묶음 같은 번호
        ob = sub.decode(ego, det, mot, copy.deepcopy(plan), data)[0]
        m = int(sub._sel_last["mode"][0]); n_case += 1
        pr = plan["prediction"][0].chunk(G, dim=2)
        regs = [p.reshape(1, 1, M, T, 2).cumsum(-2)[0, 0] for p in pr]
        with torch.no_grad():
            Pm, _ = sub.splat_occupancy(regs[i_t2][None], mot["classification"][0].sigmoid(), mot["prediction"][0].cumsum(-2),
                                        det["prediction"][0], det["classification"][0].sigmoid().max(-1).values)
            sc = torch.nn.functional.logsigmoid(cl[0, :, i_t2].reshape(M)) + torch.log((1 - Pm[0]).clamp_min(1e-6))
        ok = (m == int(sc.argmax())) and torch.equal(ob["plan_temp_2hz"], regs[i_t2][m]) and torch.equal(ob["plan_spat_2m"], regs[i_s2][m])
        n_rule_bad += int(not ok)
        n_changed += int(m != int(sub._sel_last["refer_argmax"][0]))
        # (iii) 정지 게이트: 같은 모드 번호를 쓰는 원본 box 경로와 plan_speed_* 동일 — 원본 디코더에 같은 모드를 강제해 비교
        org2 = build(c)
        def forced_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data, _m=m, _o=org2):
            bs = cls_preds[0].shape[0]; bi = torch.arange(bs)
            for i in range(_o.num_group):
                cls_preds[i] = cls_preds[i][bi, 0][bi, _m]; reg_preds[i] = reg_preds[i][bi, 0][bi, _m]
            _o._vis_modes = (reg_preds[0], cls_preds[0])
            return cls_preds, reg_preds
        org2.select = forced_select
        oa = org2.decode(ego, det, mot, copy.deepcopy(plan), data)[0]
        n_gate_bad += int(any(not torch.equal(oa[k], ob[k]) for k in oa if k.startswith("plan_speed")))
    res.update(b2d_cases=n_case, b2d_nodet_vs_orig_not_bitequal=n_nodet_bad, b2d_rule_violations=n_rule_bad,
               b2d_stopgate_vs_orig_box_not_bitequal=n_gate_bad, b2d_mode_changed_vs_refer_argmax_random=n_changed)
    print(f"[select] {res}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_navsim", type=int, default=2048)
    ap.add_argument("--nusc_splits", default="val,train")
    ap.add_argument("--only", default="select,nusc,navsim")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(8)
    from tools.select_splat_rescore import _setup
    t0 = time.time()
    cfgs = {k: _setup(v) for k, v in CFG.items()}
    import tools.splat_unify_register_20261202  # noqa: F401  (등록)
    os.makedirs(OUT, exist_ok=True)
    out = dict(time=time.strftime("%F %T"))
    if "select" in a.only:
        out["select"] = check_select(cfgs)
    if "nusc" in a.only:
        out["nusc"] = check_nusc(cfgs, a.nusc_splits.split(","))
    if "navsim" in a.only:
        out["navsim"] = check_navsim(cfgs, a.n_navsim)
    out["sec"] = round(time.time() - t0)
    fn = os.path.join(OUT, f"parity_{'_'.join(a.only.split(','))}.json")
    json.dump(out, open(fn, "w"), indent=1, ensure_ascii=False)
    print(f"→ {fn}")


if __name__ == "__main__":
    main()
