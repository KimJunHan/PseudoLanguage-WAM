# 신규(2026-12-01): GGS-N(nuScenes) 결선 CPU 시험 — docs/ggs_nusc_b2d_prep_20261201.md §3. GPU 안 씀.
#   NAVSIM 결선 시험(tools/verify_ggs/test_ggs_decoder_cpu.py)의 대역 방식(디코더 본체 SparseOneDecoder.forward/.loss 만 대역,
#   부모 MeanFlow hook 경로는 실제)을 import 해 쓰고, 자료는 실제 nuScenes 겹 B 표본(평가 파이프라인 그대로 — 영상·투영·교사 캐시·교사 기하)이다.
#   N1 좌표: lidar→GGS 회전 = 교사 기하 npz 규약, P_l·M 으로 GGS 점을 투영 = 같은 점의 라이다 좌표를 P_l 로 투영(실제 투영 행렬, 차 < 1e-3 px)
#   N2 파이프라인: 평가(test_G·test_Gshuf·test_Goff·test_none)·학습(ft_G_s0, 겹 A) 표본에 GGS 키·출처(real = 자기, donor = 공여 표, 같은 공여)·
#      공여 슬롯 줄 수(168 + 68)·영상 크기와 stride 16 격자 정합
#   N3 게이트 0: 추론 계획 출력·MeanFlow 궤적 = none 비트 동일(G·Gshuf·Goff), 학습 MeanFlow 손실 = none 비트 동일, L_rec(real·shuf 유한 > 0, off = 0)
#   N4 게이트 ≠ 0: real·shuf 출력이 교사 기하에 의존, off 무관 / 기울기가 GGS 매개변수로 흐르고 교사 사영엔 없음 / 손실 유한
#   N5 렌더 방향(프레임 정합의 직접 검사): 교사 물체를 지나는 후보 궤적(라이다 프레임)의 경유점 중심 탐침 불투명도 A 가 크고,
#      좌우 거울 궤적·회전 없는 해석(부모 _denorm)에서는 작다
#   N6 공여 슬롯 로더 = 공여 token 의 nuScenes 교사 캐시 detection·map 줄(비트 동일)
#   사용: source /home1/irteam/data-vol1/hipad_env.sh; CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/verify_ggs_nusc/test_ggs_nusc_cpu.py
import copy
import importlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tools", "verify_ggs"))
torch.set_num_threads(min(8, os.cpu_count() or 1))
import test_ggs_decoder_cpu as NV  # noqa: E402  (NAVSIM 결선 시험의 대역·추론·손실 도우미 — import 만)

D = "configs/nuscenes/v2_teacher/ggs_20261201"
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


def dc(x):
    return x.data if hasattr(x, "data") else x


def load_samples(cfg_path, idx, split="test"):
    from mmcv import Config
    from mmdet.datasets import build_dataset
    c = Config.fromfile(cfg_path)
    ds = build_dataset(c.data[split])
    if split == "train":   # 학습 샘플러(GroupInBatchSampler)가 넘기는 형식 그대로(stream_group 포함)
        return [ds[dict(idx=i, aug_config=ds.get_augmentation(), stream_group=0)] for i in idx], ds
    return [ds[i] for i in idx], ds


def main():
    from mmcv import Config
    from mmcv.utils import import_modules_from_strings
    from mmdet.models import build_detector
    cg = Config.fromfile(f"{D}/test_G.py")
    import_modules_from_strings(**cg.custom_imports)
    importlib.import_module(os.path.dirname(cg.plugin_dir).replace("/", "."))
    from projects.mmdet3d_plugin.models.decoder.noise_t import ggs_nusc as GN
    from projects.mmdet3d_plugin.models.decoder.noise_t.ggs_teacher import PlanMeanFlowHeadGGS
    calib = cg.model.head.onedecoder_head.plan_meanflow.calib
    lh = calib["lidar_height"]
    # ---------------- N2 파이프라인(겹 B 평가 표본 2 개 — 물체 ≥ 5 인 앞쪽 표본)
    z = np.load("results/ggs_nusc_20261201/teacher_geom_nusc_train.npz")
    tok_i = {t: i for i, t in enumerate(z["tokens"].astype(str))}
    ev = json.load(open("results/ggs_nusc_20261201/eval_tokens_B_stride4.json"))
    pick = [k for k, t in zip(ev["indices"], ev["tokens"]) if z["obj"][tok_i[t], :, 0].sum() >= 5][:2]
    S = {}
    for arm in ("G", "Gshuf", "Goff", "none"):
        S[arm], ds = load_samples(f"{D}/test_{arm}.py", pick)
    donor = json.load(open("results/ggs_nusc_20261201/donor_map_nusc_train.json"))["donor"]
    ok = True
    for k in range(2):
        mG, mS, mO = (dc(S[a][k]["img_metas"]) for a in ("G", "Gshuf", "Goff"))
        tok = mG["token"]
        ok &= mG["teacher_geom_src"] == tok and mO["teacher_geom_src"] == tok
        ok &= mS["teacher_geom_src"] == donor[tok] == mS["teacher_slots_src"] != tok
        ok &= int(dc(S["Gshuf"][k]["qwen_hidden_ggs"]).shape[1]) == 168 + 68
        ok &= "teacher_geom_obj" not in S["none"][k]
    check("N2a 평가 파이프라인(겹 B): 출처 real = 자기·donor = 공여 표(기하·슬롯 같은 공여)·공여 슬롯 236 줄·none 군은 GGS 키 없음", ok)
    iwh = np.asarray(dc(S["G"][0]["image_wh"]))
    check("N2b 영상 크기 704×256(6 캠) → stride 16 격자 44×16", iwh.shape == (6, 2) and (iwh == [704, 256]).all(), f"{iwh[0].tolist()}")
    tr, dtr = load_samples(f"{D}/ft_Gshuf_s0.py", [0], split="train")
    tm = dc(tr[0]["img_metas"])
    check("N2c 학습 파이프라인(겹 A, Gshuf): GGS 키·SFT 정답·출처 공여",
          "teacher_geom_obj" in tr[0] and "gt_ego_plan_sft_2hz" in tr[0] and tm["teacher_geom_src"] == donor[tm["token"]] != tm["token"]
          and dtr.ann_file.endswith("ggsA_train.pkl"))
    # ---------------- N1 좌표
    P = torch.as_tensor(np.asarray(dc(S["G"][0]["projection_mat"]))).double()[None]   # float64: 대수 항등 검사(float32 는 근거리 점에서 반올림 0.02 px 수준)          # (1,6,4,4) 라이다 → 영상
    M = GN.ggs_to_lidar_mat(lh, dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    pl = (torch.randn(1, 50, 3, generator=g) * torch.tensor([15.0, 25.0, 1.0]) + torch.tensor([0.0, 5.0, -1.0])).double()   # 라이다 점
    pg = torch.stack([pl[..., 1], -pl[..., 0], pl[..., 2] + lh], -1)                          # GGS 점
    h1 = torch.einsum("bnij,bkj->bnki", P, torch.cat([pl, torch.ones_like(pl[..., :1])], -1))
    h2 = torch.einsum("bnij,bkj->bnki", P @ M, torch.cat([pg, torch.ones_like(pg[..., :1])], -1))
    front = h1[..., 2] > 0.5
    e = ((h1[..., :2] / h1[..., 2:3]) - (h2[..., :2] / h2[..., 2:3]))[front].abs().max()
    check("N1a P_l·M(GGS 점) = P_l(라이다 점) — 실제 nuScenes 투영, 앞쪽 점 화소 차", float(e) < 1e-6 and bool(front.any()), f"최대 {float(e):.2e} px")
    xy = torch.tensor([[3.0, 10.0]])
    check("N1b 궤적 회전 lidar_to_ggs_xy: (x 오른쪽 3, y 전방 10) → (전방 10, 왼쪽 −3)", torch.equal(GN.lidar_to_ggs_xy(xy), torch.tensor([[10.0, -3.0]])))
    # 교사 npz 와 GT 의 정렬 수치는 tools/nuscenes/ggs/check_geom_align_nusc.py(문서 §2)
    # ---------------- 디코더(대역)
    torch.manual_seed(0)
    none = build_detector(Config.fromfile(f"{D}/test_none.py").model).head.onedecoder_head
    torch.manual_seed(0)
    gg = build_detector(cg.model).head.onedecoder_head
    with torch.no_grad():
        gen = torch.Generator().manual_seed(1)
        for p in none.plan_meanflow.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=gen))
    miss = gg.load_state_dict(none.state_dict(), strict=False)
    check("N3a GGS 디코더에 none 가중치 적재: 빠진 키 = plan_meanflow.ggs_* 뿐", all(k.startswith("plan_meanflow.ggs_") for k in miss.missing_keys)
          and not miss.unexpected_keys, f"빠짐 {len(miss.missing_keys)}")
    NV.install_stub()
    NV.patch_modules(none)
    arms = {}
    for src in ("real", "donor", "off"):
        d = copy.deepcopy(gg); NV.patch_modules(d); d.plan_meanflow.teacher_source = src; arms[src] = d
    arm_of = dict(real="G", donor="Gshuf", off="Goff")

    def make_metas(arm, dec, seed=0, geom_swap=False):
        smp = S[arm]
        B = len(smp)
        gen = torch.Generator().manual_seed(seed)
        m = {}
        if arm != "none":
            o = [np.asarray(dc(x["teacher_geom_obj"])) for x in smp]; p = [np.asarray(dc(x["teacher_geom_map"])) for x in smp]
            if geom_swap:
                o, p = o[::-1], p[::-1]
            m["teacher_geom_obj"] = torch.as_tensor(np.stack(o)); m["teacher_geom_map"] = torch.as_tensor(np.stack(p))
        m["qwen_hidden"] = torch.stack([dc(x["qwen_hidden"]) for x in smp]).squeeze(1)
        m["qwen_mask"] = torch.stack([dc(x["qwen_mask"]) for x in smp]).squeeze(1)
        m["qwen_type"] = torch.stack([dc(x["qwen_type"]) for x in smp]).squeeze(1).long()
        if arm == "Gshuf":
            m["qwen_hidden_ggs"] = torch.stack([dc(x["qwen_hidden_ggs"]) for x in smp])
            m["qwen_mask_ggs"] = torch.stack([dc(x["qwen_mask_ggs"]) for x in smp]); m["qwen_type_ggs"] = torch.stack([dc(x["qwen_type_ggs"]) for x in smp])
        m["img_metas"] = [dict(dc(x["img_metas"])) for x in smp]
        m["projection_mat"] = torch.as_tensor(np.stack([np.asarray(dc(x["projection_mat"])) for x in smp])).float()
        m["image_wh"] = torch.as_tensor(np.stack([np.asarray(dc(x["image_wh"])) for x in smp])).float()
        anc = dec.plan_instance_bank.anchor.detach().float().reshape(-1, 12)[:48]
        m["_anchor"] = anc[None].expand(B, -1, -1) + 0.3 * torch.randn(B, 48, 12, generator=gen)
        m["_inst"] = torch.randn(B, 48, 256, generator=gen); m["_emb"] = torch.randn(B, 48, 256, generator=gen)
        m["_pred"] = torch.randn(B, 1, 48, 6, 2, generator=gen)
        NV.STUB["y"] = anc[None].expand(B, -1, -1) + 0.5 * torch.randn(B, 48, 12, generator=gen)
        gt = torch.randn(B, 6, 2, generator=gen) * 0.3 + torch.tensor([0.0, 2.0])               # 라이다: 전방 = +y
        m["gt_ego_fut_trajs_2hz"] = gt; m["gt_ego_plan_sft_2hz"] = gt.clone(); m["gt_ego_fut_masks_2hz"] = torch.ones(B, 6)
        m["gt_ego_fut_cmd"] = torch.nn.functional.one_hot(torch.arange(B) % 3, 3).float()
        fm = [torch.randn(B, 6, 256, 256 // s, 704 // s, generator=gen) for s in (4, 8, 16, 32)]
        return m, fm

    m, fm = make_metas("none", none, seed=3)
    pa, ta = NV.infer(none, m, fm)
    for src, d in arms.items():
        mm_, fm_ = make_metas(arm_of[src], d, seed=3)
        pb, tb = NV.infer(d, mm_, fm_)
        check(f"N3b 게이트 0 ({src}): 추론 계획 출력·MeanFlow 궤적 = none 비트 동일", torch.equal(pa, pb) and torch.equal(ta, tb))
    m, fm = make_metas("none", none, seed=4)
    la = NV.train_loss(none, m, fm)
    LR = {}
    for src, d in arms.items():
        mm_, fm_ = make_metas(arm_of[src], d, seed=4)
        lb = NV.train_loss(d, mm_, fm_)
        LR[src] = lb
        check(f"N3c 게이트 0 ({src}): plan_loss_meanflow·mse = none 비트 동일(같은 난수)",
              torch.equal(la["plan_loss_meanflow"], lb["plan_loss_meanflow"]) and torch.equal(la["plan_meanflow_mse"], lb["plan_meanflow_mse"]))
    rr, rs, ro = (LR[k]["plan_loss_ggs_rec"] for k in ("real", "donor", "off"))
    check("N3d L_rec: real·shuf 유한 > 0, off = 0", bool(torch.isfinite(rr)) and rr.item() > 0 and bool(torch.isfinite(rs)) and rs.item() > 0
          and ro.item() == 0.0, f"real {rr.item():.4f}, shuf {rs.item():.4f}, off {ro.item():.4f}, 유효 Gaussian real {LR['real']['plan_ggs_n_valid'].item():.1f}")
    # ---------------- N4 게이트 ≠ 0
    for d in arms.values():
        with torch.no_grad():
            gen = torch.Generator().manual_seed(11)
            d.plan_meanflow.ggs_cond.gate.copy_(torch.randn(d.plan_meanflow.ggs_cond.gate.shape, generator=gen) * 0.5)
    res = {}
    for src, d in arms.items():
        for sw in (False, True):
            mm_, fm_ = make_metas(arm_of[src], d, seed=5, geom_swap=sw)
            if sw:   # 기하만 바꾸고 출처 검사는 통과시키는 값 교환(표본 0↔1 기하)
                pass
            res[(src, sw)] = NV.infer(d, mm_, fm_)[1]
    check("N4a real: 출력이 교사 기하에 의존", not torch.equal(res[("real", False)], res[("real", True)]))
    check("N4b shuf: 출력이 (공여) 교사 기하에 의존", not torch.equal(res[("donor", False)], res[("donor", True)]))
    check("N4c off: 출력이 교사 기하와 무관(비트 동일)", torch.equal(res[("off", False)], res[("off", True)]))
    d = arms["real"]; d.zero_grad(set_to_none=True)
    mm_, fm_ = make_metas("G", d, seed=6)
    l = NV.train_loss(d, mm_, fm_)
    (l["plan_loss_meanflow"] + l["plan_loss_ggs_rec"]).backward()
    pm = d.plan_meanflow
    gsum = lambda mod: sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None)  # noqa: E731
    check("N4d 기울기 → 특징 장·게이트·재구성 사영, 교사 사영 없음, 손실 유한",
          gsum(pm.ggs_field.tok_proj) > 0 and gsum(pm.ggs_field.img_proj) > 0 and float(pm.ggs_cond.gate.grad.abs().sum()) > 0
          and float(pm.ggs_rec.weight.grad.abs().sum()) > 0
          and all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in d.qwen_token_attn.parameters())
          and all(bool(torch.isfinite(v).all()) for v in l.values()))
    x = dict(mm_); x["img_metas"] = [dict(a, teacher_geom_src="zz") for a in mm_["img_metas"]]
    check("N4e 출처 검사 예외(실제 ≠ 자기)", raises(lambda: NV.infer(d, x, fm_)))
    # ---------------- N5 렌더 방향
    pm = arms["real"].plan_meanflow
    obj = torch.as_tensor(np.asarray(dc(S["G"][0]["teacher_geom_obj"])))[None].float()
    mp = torch.as_tensor(np.asarray(dc(S["G"][0]["teacher_geom_map"])))[None].float()
    zt = torch.zeros(1, 8, 256); zm = torch.zeros(1, 12, 256)
    with torch.no_grad():
        gs, fld, ctx = pm.build_context(obj, mp, zt, zm, zt, zm)
        ctx = dict(ctx); ctx["valid"] = ctx["valid"].clone(); ctx["valid"][:, 8:] = False   # 지도 끔(물체만으로 방향 검사)
        tau0 = ctx["mean"][0, :8, 0]                                                     # (8,2) τ = 0.5 s GGS 위치
        cand = [k for k in range(8) if bool(gs["obj_valid"][0, k]) and abs(float(tau0[k, 1])) > 3.0 and 3.0 < float(tau0[k, 0]) < 25.0]
        if not cand:
            cand = [k for k in range(8) if bool(gs["obj_valid"][0, k]) and abs(float(tau0[k, 1])) > 2.0]
        k = max(cand, key=lambda q: float(fld["obj_op"][0, q]))
        pgx, pgy = float(tau0[k, 0]), float(tau0[k, 1])
        ds_ = torch.linspace(1.0, 2.0, 6)
        lid = torch.stack([-pgy * ds_, pgx * ds_], -1)                                   # 라이다 궤적: 첫 경유점 = 물체(τ 0.5 s) 위치
        ns, no = pm.ggs_norm_scale, pm.ggs_norm_offset
        zn = ((lid - no) / ns).reshape(1, -1)
        A = lambda traj_m: float(pm.ggs_cond.render_rows(traj_m, ctx, torch.zeros(1, dtype=torch.long))[0, 0, 7, -1])  # noqa: E731
        a_ok = A(pm._denorm(zn))
        mir = lid * torch.tensor([-1.0, 1.0])
        a_mir = A(pm._denorm(((mir - no) / ns).reshape(1, -1)))
        a_par = A(PlanMeanFlowHeadGGS._denorm(pm, zn))                                   # 회전 없는(NAVSIM 프레임) 해석
    check("N5 렌더 방향: 교사 물체를 지나는 궤적의 중심 탐침 A 가 거울 궤적·회전 없는 해석보다 큼",
          a_ok > 0.2 and a_ok > 3 * max(a_mir, a_par), f"물체 GGS ({pgx:.1f}, {pgy:.1f}), A 맞음 {a_ok:.3f} / 거울 {a_mir:.3f} / 회전 없음 {a_par:.3f}")
    # ---------------- N6 공여 슬롯 로더
    from projects.mmdet3d_plugin.models.encoder.vl_tokens_cache.loading import LoadTeacherCacheNusc
    lc = LoadTeacherCacheNusc(cache_root="data/nuscenes/laq_cache", require_index=False)
    tok = dc(S["Gshuf"][0]["img_metas"])["token"]
    dd = lc(dict(token=donor[tok]))
    keep = (dd["qwen_type"].data[0] == 1) | (dd["qwen_type"].data[0] == 4)
    check("N6 공여 슬롯 = 공여 token nuScenes 캐시 detection·map 줄(비트 동일)",
          torch.equal(dc(S["Gshuf"][0]["qwen_hidden_ggs"])[0], dd["qwen_hidden"].data[0][keep]))
    print("\n결과:", "모두 통과" if not FAIL else f"실패 {len(FAIL)} 개: {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
