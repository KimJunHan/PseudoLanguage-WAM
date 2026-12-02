# 신규(2026-12-01): GGS 디코더 결선(models/decoder/noise_t/ggs_decoder.py) CPU 시험 — docs/ggs_planner_design_20261201.md §6 남은 구현 4.
#   GPU 안 씀. 실제 NAVSIM 평가 config(mf: meanflow_20261130/test_mf.py, GGS: ggs_20261201/test_G.py)로 디코더를 CPU 빌드하고,
#   CUDA 확장이 필요한 디코더 본체(SparseOneDecoder.forward / .loss)만 시험용 대역으로 바꾼다(두 모델에 똑같이 적용 → 비교는 공정).
#   대역 forward 는 부모 MeanFlow 가 hook 을 다는 plan_diffusion·plan_refine[-1] 을 실제로 호출해 hook 경로를 그대로 탄다.
#   교사 기하·교사 캐시는 실제 navtrain 자료(results/ggs_20261201/teacher_geom_navtrain.npz, data/navsim/laq_cache)를 실제 로더로 읽는다.
#   D1 슬롯 풀링 = 동결 사영 뒤 수동 마스크 평균, 기울기 없음 / D2 영상 표집(선형 장에서 정확, 안 보이면 0) / D3 FPN 수준 고르기(DFA 형식 = 목록 형식)
#   D4 게이트 0: 추론 출력·MeanFlow 궤적 = mf 모델 비트 동일(G·Gshuf·Goff) / D5 게이트 0: 학습 MeanFlow 손실 = mf 비트 동일(같은 난수), L_rec(real·shuf 유한 > 0, off = 0)
#   D6 게이트 ≠ 0: real·shuf 는 교사 기하에 의존, off 는 무관; shuf 는 공여 슬롯에 의존하고 실제 슬롯과 무관 / D7 기울기 흐름(GGS 매개변수 ≠ 0, 교사 사영 없음)
#   D8 출처 검사 예외(공여 = 자기, 실제 ≠ 자기, 기하 누락, 공여 슬롯 = 실제 슬롯) / D9 배치 독립(B=2 결과 = 표본별 결과) / D10 실제 로더(공여 슬롯 = 공여 token 캐시)
#   사용: source /home1/irteam/data-vol1/hipad_env.sh; CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_ggs/test_ggs_decoder_cpu.py
import copy
import importlib
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
torch.set_num_threads(min(8, os.cpu_count() or 1))
FAIL = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not cond:
        FAIL.append(name)


def raises(fn):
    try:
        fn()
    except (RuntimeError, ValueError, KeyError):
        return True
    return False


def build():
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from mmdet.models import build_detector
    cg = Config.fromfile("configs/navsim/v2_teacher/ggs_20261201/test_G.py")
    import_modules_from_strings(**cg.custom_imports)
    importlib.import_module(os.path.dirname(cg.plugin_dir).replace("/", "."))
    cm = Config.fromfile("configs/navsim/v2_teacher/meanflow_20261130/test_mf.py")
    torch.manual_seed(0)
    mf = build_detector(cm.model).head.onedecoder_head
    torch.manual_seed(0)
    gg = build_detector(cg.model).head.onedecoder_head
    with torch.no_grad():   # mf 머리에 0 이 아닌 값(출력층 0 초기화라 그대로면 비교가 약함)
        g = torch.Generator().manual_seed(1)
        for p in mf.plan_meanflow.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    miss = gg.load_state_dict(mf.state_dict(), strict=False)
    return mf, gg, miss, cg


# ---------------------------------------------------------------- 대역
STUB = {}


def install_stub():
    from projects.mmdet3d_plugin.models.decoder.unified_decoder import SparseOneDecoder

    def fwd(self, img, feature_maps, metas):
        self.plan_diffusion(metas["_anchor"], map_memory=None)
        self.plan_refine[-1](metas["_inst"], None, metas["_emb"], True)
        return (None, None, None, dict(prediction=[metas["_pred"].clone()]), None)

    def loss(self, *a, **k):
        return {}
    STUB["orig"] = (SparseOneDecoder.forward, SparseOneDecoder.loss)
    SparseOneDecoder.forward, SparseOneDecoder.loss = fwd, loss


def patch_modules(dec):
    dec.plan_diffusion.forward = lambda *a, **k: None
    dec.plan_refine[-1].forward = lambda *a, **k: (STUB["y"],)


# ---------------------------------------------------------------- 자료
def cams(B):
    Kc = torch.tensor([[400.0, 0, 256], [0, 400.0, 128], [0, 0, 1]])
    P = torch.zeros(B, 3, 4, 4)
    for n, yaw in enumerate([0.9, 0.0, -0.9]):
        c, s = math.cos(yaw), math.sin(yaw)
        Rz = torch.tensor([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
        Rc = torch.tensor([[0, -1.0, 0], [0, 0, -1.0], [1.0, 0, 0]]) @ Rz
        P[:, n, :3, :3] = Kc @ Rc; P[:, n, :3, 3] = Kc @ torch.tensor([0.0, 1.5, 0.0]); P[:, n, 3, 3] = 1
    return P


def real_inputs(n=4):
    """실제 navtrain token n 개의 교사 기하(real·donor)와 교사 캐시(7 폴더 + 공여 detection·map)."""
    from projects.mmdet3d_plugin.models.decoder.noise_t.ggs_loading import LoadTeacherGeomNavsim
    from projects.mmdet3d_plugin.models.decoder.noise_t.ggs_decoder import LoadTeacherDonorSlotsNavsim
    from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading import LoadTeacherCacheNusc
    geom = "results/ggs_20261201/teacher_geom_navtrain.npz"
    donor = "results/ggs_20261201/donor_map_navtrain.json"
    z = np.load(geom)
    toks = [str(t) for t in z["tokens"]]
    nobj = z["obj"][..., 0].sum(1)
    pick = [toks[i] for i in np.flatnonzero(nobj >= 5)[:n]]
    lr, ld = LoadTeacherGeomNavsim(geom, "real"), LoadTeacherGeomNavsim(geom, "donor", donor)
    lc = LoadTeacherCacheNusc(cache_root="data/navsim/laq_cache", require_index=False)
    ls = LoadTeacherDonorSlotsNavsim(map_file=donor, cache_root="data/navsim/laq_cache", require_index=False)
    out = []
    for t in pick:
        a, b = lr(dict(token=t)), ld(dict(token=t))
        c = lc(dict(token=t)); s = ls(dict(token=t))
        out.append(dict(token=t, obj=a["teacher_geom_obj"], mp=a["teacher_geom_map"], obj_d=b["teacher_geom_obj"], mp_d=b["teacher_geom_map"],
                        src_d=b["teacher_geom_src"], qh=c["qwen_hidden"].data[0], qm=c["qwen_mask"].data[0], qt=c["qwen_type"].data[0],
                        sh=s["qwen_hidden_ggs"].data[0], sm=s["qwen_mask_ggs"].data[0], st=s["qwen_type_ggs"].data[0], ssrc=s["teacher_slots_src"]))
    return out, lc


def make_metas(recs, dec, source, seed=0, geom_swap=False):
    B = len(recs)
    g = torch.Generator().manual_seed(seed)
    m = {}
    use_d = source == "donor"
    o = [r["obj_d"] if use_d else r["obj"] for r in recs]
    p = [r["mp_d"] if use_d else r["mp"] for r in recs]
    if geom_swap:
        o, p = o[::-1], p[::-1]
    m["teacher_geom_obj"] = torch.as_tensor(np.stack(o)); m["teacher_geom_map"] = torch.as_tensor(np.stack(p))
    m["qwen_hidden"] = torch.stack([r["qh"] for r in recs]).squeeze(1); m["qwen_mask"] = torch.stack([r["qm"] for r in recs]).squeeze(1)
    m["qwen_type"] = torch.stack([r["qt"] for r in recs]).squeeze(1).long()
    m["qwen_hidden_ggs"] = torch.stack([r["sh"] for r in recs]); m["qwen_mask_ggs"] = torch.stack([r["sm"] for r in recs])
    m["qwen_type_ggs"] = torch.stack([r["st"] for r in recs])
    m["img_metas"] = [dict(token=r["token"], teacher_geom_src=(r["src_d"] if use_d else r["token"]), teacher_slots_src=r["ssrc"]) for r in recs]
    m["projection_mat"] = cams(B); m["image_wh"] = torch.tensor([512.0, 256.0]).expand(B, 3, 2).clone()
    anc = dec.plan_instance_bank.anchor.detach().float()[:48]
    m["_anchor"] = anc[None].expand(B, -1, -1) + 0.3 * torch.randn(B, 48, anc.shape[-1], generator=g)
    m["_inst"] = torch.randn(B, 48, 256, generator=g); m["_emb"] = torch.randn(B, 48, 256, generator=g)
    m["_pred"] = torch.randn(B, 1, 48, 8, 2, generator=g)
    STUB["y"] = anc[None].expand(B, -1, -1) + 0.5 * torch.randn(B, 48, anc.shape[-1], generator=g)
    gt = torch.randn(B, 8, 2, generator=g) * 0.3 + torch.tensor([2.0, 0.0])
    m["gt_ego_fut_trajs_2hz"] = gt; m["gt_ego_plan_sft_2hz"] = gt.clone(); m["gt_ego_fut_masks_2hz"] = torch.ones(B, 8)
    m["gt_ego_fut_cmd"] = torch.nn.functional.one_hot(torch.arange(B) % 3, 3).float()
    fm = [torch.randn(B, 3, 256, 256 // s, 512 // s, generator=g) for s in (4, 8, 16, 32)]
    return m, fm


def infer(dec, metas, fm):
    dec.eval()
    with torch.no_grad():
        outs = dec(None, fm, metas)
    return outs[3]["prediction"][-1].clone(), dec.meanflow_last["traj"].clone()


def train_loss(dec, metas, fm, seed=7):
    dec.train()
    torch.manual_seed(seed)
    outs = dec(None, fm, metas)
    return dec.loss(None, None, None, outs[3], None, metas)


def main():
    from projects.mmdet3d_plugin.models.decoder.noise_t import ggs_decoder as GD
    from projects.mmdet3d_plugin.ops import feature_maps_format
    mf, gg, miss, cg = build()
    check("D0 GGS 디코더에 mf 가중치 적재: 빠진 키 = plan_meanflow.ggs_* 뿐·남는 키 없음",
          all(k.startswith("plan_meanflow.ggs_") for k in miss.missing_keys) and not miss.unexpected_keys, f"빠짐 {len(miss.missing_keys)}")
    install_stub()
    for d in (mf, gg):
        patch_modules(d)
    arms = {}
    for src in ("real", "donor", "off"):
        d = copy.deepcopy(gg); patch_modules(d); d.plan_meanflow.teacher_source = src; arms[src] = d
    recs, lc = real_inputs(4)
    recs2 = recs[:2]
    # ---------------- D1 슬롯 풀링
    m, fm = make_metas(recs2, gg, "real")
    pk = lambda h, t: gg.qwen_token_attn.project_kv(h, qwen_type=t, dtype=torch.float32)[0]  # noqa: E731
    ot, mt = GD.pool_teacher_slots(pk, m["qwen_hidden"], m["qwen_mask"], m["qwen_type"])
    with torch.no_grad():
        kv = pk(m["qwen_hidden"], m["qwen_type"])
    det = (m["qwen_type"][0] == 1).nonzero()[:, 0]; mp_ = (m["qwen_type"][0] == 4).nonzero()[:, 0]
    man_o = torch.stack([kv[b, det].reshape(8, 21, -1).mul(m["qwen_mask"][b, det].reshape(8, 21, 1).float()).sum(1)
                         / m["qwen_mask"][b, det].reshape(8, 21, 1).float().sum(1).clamp_min(1) for b in range(2)])
    man_m = torch.stack([kv[b, mp_].mul(m["qwen_mask"][b, mp_, None].float()).sum(0) / m["qwen_mask"][b, mp_].float().sum().clamp_min(1)
                         for b in range(2)])
    check("D1a 슬롯 풀링 = 동결 사영(전체 줄) 뒤 칸별 마스크 평균(물체 8 × 21, 지도 68)", torch.allclose(ot, man_o, atol=1e-5)
          and torch.allclose(mt[:, 0], man_m, atol=1e-5) and tuple(ot.shape) == (2, 8, 256) and tuple(mt.shape) == (2, 12, 256),
          f"최대차 {float((ot - man_o).abs().max()):.2e}")
    check("D1b 슬롯 토큰 기울기 없음(동결)", not ot.requires_grad and not mt.requires_grad)
    bad = m["qwen_type"].clone(); bad[0, (bad[0] == 1).nonzero()[0, 0]] = 2
    check("D1c 폴더 토큰 수가 다르면 예외", raises(lambda: GD.pool_teacher_slots(pk, m["qwen_hidden"], m["qwen_mask"], bad)))
    # ---------------- D2 영상 표집
    B, h, w = 1, 16, 32
    xs = (torch.arange(w) + 0.5) * 16; ys = (torch.arange(h) + 0.5) * 16
    feat = torch.stack([xs[None].expand(h, w), ys[:, None].expand(h, w)], 0)[None, None].expand(B, 3, 2, h, w).clone()
    P = cams(B)
    pts = torch.tensor([[[15.0, 1.0, 0.5], [20.0, -2.0, 0.0], [-10.0, 0.0, 0.5]]])
    sf = GD.sample_img_feats(feat, P, (512, 256), pts)
    Xh = torch.cat([pts, torch.ones(1, 3, 1)], -1)
    hh = torch.einsum("bnij,bkj->bnki", P, Xh); uv = hh[..., :2] / hh[..., 2:3]
    vis = (hh[..., 2] > 0.5) & (uv[..., 0] >= 8) & (uv[..., 0] < 504) & (uv[..., 1] >= 8) & (uv[..., 1] < 248)
    exp = (uv * vis[..., None]).sum(1) / vis.sum(1).clamp_min(1)[..., None]
    check("D2a 쌍선형 표집 = 투영 화소 좌표(선형 장, 보이는 카메라 평균)", torch.allclose(sf[0, :2], exp[0, :2], atol=1e-3) and bool(vis[0, :, :2].any(0).all()),
          f"{sf[0, :2].tolist()} vs {exp[0, :2].tolist()}")
    check("D2b 카메라 뒤(안 보임) → 0", float(sf[0, 2].abs().max()) == 0.0)
    # ---------------- D3 FPN 수준
    lv = GD.pick_fpn_level(fm, (512, 256), 16)
    dfa = feature_maps_format([f.clone() for f in fm])
    lv2 = GD.pick_fpn_level(dfa, (512, 256), 16)
    check("D3 stride 16 수준: 목록 형식 = DFA 형식 역변환, 모양 (B,3,256,16,32)", torch.equal(lv, lv2) and tuple(lv.shape) == (2, 3, 256, 16, 32))
    # ---------------- D4 게이트 0 추론 비트 동일
    m, fm = make_metas(recs2, mf, "real", seed=3)
    pa, ta = infer(mf, m, fm)
    for src, d in arms.items():
        mm_, fm_ = make_metas(recs2, d, src, seed=3)
        pb, tb = infer(d, mm_, fm_)
        check(f"D4 게이트 0 ({src}): 추론 계획 출력·MeanFlow 궤적 = mf 비트 동일", torch.equal(pa, pb) and torch.equal(ta, tb))
    # ---------------- D5 게이트 0 학습 손실
    m, fm = make_metas(recs2, mf, "real", seed=4)
    la = train_loss(mf, m, fm)
    LR = {}
    for src, d in arms.items():
        mm_, fm_ = make_metas(recs2, d, src, seed=4)
        lb = train_loss(d, mm_, fm_)
        LR[src] = lb
        check(f"D5a 게이트 0 ({src}): plan_loss_meanflow·mse = mf 비트 동일(같은 난수 순서)",
              torch.equal(la["plan_loss_meanflow"], lb["plan_loss_meanflow"]) and torch.equal(la["plan_meanflow_mse"], lb["plan_meanflow_mse"]),
              f"{la['plan_loss_meanflow'].item():.6e} vs {lb['plan_loss_meanflow'].item():.6e}")
    rr, rs, ro = (LR[k]["plan_loss_ggs_rec"] for k in ("real", "donor", "off"))
    check("D5b L_rec: real·shuf 유한 > 0, off = 0", bool(torch.isfinite(rr)) and rr.item() > 0 and bool(torch.isfinite(rs)) and rs.item() > 0
          and ro.item() == 0.0, f"real {rr.item():.4f}, shuf {rs.item():.4f}, off {ro.item():.4f}")
    # ---------------- D6 게이트 ≠ 0
    for d in arms.values():
        with torch.no_grad():
            g = torch.Generator().manual_seed(11)
            d.plan_meanflow.ggs_cond.gate.copy_(torch.randn(d.plan_meanflow.ggs_cond.gate.shape, generator=g) * 0.5)
            d.plan_meanflow.ggs_field.op_delta.weight.copy_(torch.randn(d.plan_meanflow.ggs_field.op_delta.weight.shape, generator=g) * 0.1)
    res = {}
    for src, d in arms.items():
        for sw in (False, True):
            mm_, fm_ = make_metas(recs2, d, src, seed=5, geom_swap=sw)
            res[(src, sw)] = infer(d, mm_, fm_)[1]
    check("D6a real: 출력이 교사 기하에 의존(기하 교환 → 다름)", not torch.equal(res[("real", False)], res[("real", True)]))
    check("D6b shuf: 출력이 (공여) 교사 기하에 의존", not torch.equal(res[("donor", False)], res[("donor", True)]))
    check("D6c off: 출력이 교사 기하와 무관(비트 동일)", torch.equal(res[("off", False)], res[("off", True)]))
    d = arms["donor"]
    mm_, fm_ = make_metas(recs2, d, "donor", seed=5)
    base = infer(d, mm_, fm_)[1]
    m2 = dict(mm_); m2["qwen_hidden_ggs"] = mm_["qwen_hidden_ggs"].flip(0); m2["qwen_mask_ggs"] = mm_["qwen_mask_ggs"].flip(0)
    m2["qwen_type_ggs"] = mm_["qwen_type_ggs"].flip(0)
    m2["img_metas"] = [dict(x, teacher_slots_src=y["teacher_slots_src"]) for x, y in zip(mm_["img_metas"], mm_["img_metas"][::-1])]
    m2["img_metas"] = [dict(x, teacher_slots_src=x["teacher_geom_src"]) for x in m2["img_metas"]]   # 출처 검사는 통과시키고 값만 바꿈
    check("D6d shuf: 출력이 공여 슬롯 토큰에 의존", not torch.equal(base, infer(d, m2, fm_)[1]))
    m3 = dict(mm_); m3["qwen_hidden"] = torch.randn(mm_["qwen_hidden"].shape).to(torch.bfloat16)
    check("D6e shuf: GGS 출력이 실제 교사 슬롯과 무관(디코더 본체 대역 아래)", torch.equal(base, infer(d, m3, fm_)[1]))
    # ---------------- D7 기울기
    d = arms["real"]
    d.zero_grad(set_to_none=True)
    mm_, fm_ = make_metas(recs2, d, "real", seed=6)
    l = train_loss(d, mm_, fm_)
    (l["plan_loss_meanflow"] + l["plan_loss_ggs_rec"]).backward()
    pm = d.plan_meanflow
    gs = lambda mod: sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)  # noqa: E731
    check("D7a 기울기 → 특징 장(교사 토큰 사영·영상 사영·불투명도)·게이트·재구성 사영",
          gs(pm.ggs_field.tok_proj) > 0 and gs(pm.ggs_field.img_proj) > 0 and float(pm.ggs_field.op_delta.weight.grad.abs().sum()) > 0
          and float(pm.ggs_cond.gate.grad.abs().sum()) > 0 and float(pm.ggs_rec.weight.grad.abs().sum()) > 0)
    check("D7b 교사 사영(qwen_token_attn)에는 기울기 없음", all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in d.qwen_token_attn.parameters()))
    check("D7c 손실 유한", all(bool(torch.isfinite(v).all()) for v in l.values()))
    # ---------------- D8 출처 검사
    dr, dd = arms["real"], arms["donor"]
    mr, fr = make_metas(recs2, dr, "real", seed=1)
    md, fd = make_metas(recs2, dd, "donor", seed=1)
    e = []
    x = dict(md); x["img_metas"] = [dict(a, teacher_geom_src=a["token"]) for a in md["img_metas"]]; e.append(raises(lambda: infer(dd, x, fd)))
    x = dict(mr); x["img_metas"] = [dict(a, teacher_geom_src="zz") for a in mr["img_metas"]]; e.append(raises(lambda: infer(dr, x, fr)))
    x = dict(mr); x.pop("teacher_geom_obj"); e.append(raises(lambda: infer(dr, x, fr)))
    x = dict(md); x["qwen_hidden_ggs"] = md["qwen_hidden"][:, None]; x["qwen_type_ggs"] = md["qwen_type"][:, None]
    x["qwen_mask_ggs"] = md["qwen_mask"][:, None]; e.append(raises(lambda: infer(dd, x, fd)))
    x = dict(md); x["img_metas"] = [dict(a, teacher_slots_src="zz") for a in md["img_metas"]]; e.append(raises(lambda: infer(dd, x, fd)))
    x = dict(mr); x["img_metas"] = [{k: v for k, v in a.items() if k != "teacher_geom_src"} for a in mr["img_metas"]]; e.append(raises(lambda: infer(dr, x, fr)))
    check("D8 출처 검사 예외 6 종(공여=자기, 실제≠자기, 기하 누락, 공여 슬롯=실제, 슬롯·기하 출처 다름, 출처 기록 없음)", all(e), f"{sum(e)}/6")
    # ---------------- D9 배치 독립(부동소수 합산 순서 차이는 mf 모델의 같은 비교를 기준으로 잰다)
    def batch_gap(d, src):
        mm_, fm_ = make_metas(recs2, d, src, seed=9)
        y_full = STUB["y"]
        full = infer(d, mm_, fm_)[1]
        sep = []
        for b in range(2):
            mb = {k: v[b:b + 1] for k, v in mm_.items()}
            STUB["y"] = y_full[b:b + 1]
            sep.append(infer(d, mb, [f[b:b + 1] for f in fm_])[1])
        STUB["y"] = y_full
        return float((full - torch.cat(sep)).abs().max()), float(full.abs().max())
    gm_, sc = batch_gap(mf, "real")
    gg_, _ = batch_gap(arms["real"], "real")
    check("D9 배치 독립: B=2 행 색인(row2s) 결과 = 표본별 결과(차 ≤ 상대 1e-5·궤적 크기, mf 같은 비교와 같은 수준)",
          gg_ <= 1e-5 * sc, f"GGS 최대차 {gg_:.2e}, mf 최대차 {gm_:.2e}, 궤적 최대 {sc:.1f} m")
    # ---------------- D10 실제 로더
    r = recs[0]
    dc = lc(dict(token=r["ssrc"]))
    keep = (dc["qwen_type"].data[0] == 1) | (dc["qwen_type"].data[0] == 4)
    check("D10a 공여 슬롯 로더 = 공여 token 캐시의 detection·map 줄(비트 동일)·출처 = 기하 공여",
          torch.equal(r["sh"], dc["qwen_hidden"].data[0][keep]) and r["ssrc"] == r["src_d"] and r["ssrc"] != r["token"])
    dm = json.load(open("results/ggs_20261201/donor_map_navtrain.json"))["donor"]
    check("D10b 공여 표 = T2 와 같은 규칙(같은 시드) — 고정점 0·자기 로그 아님은 표의 checks 에 기록", all(dm[x["token"]] == x["ssrc"] for x in recs))
    print("\n결과:", "모두 통과" if not FAIL else f"실패 {len(FAIL)} 개: {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
