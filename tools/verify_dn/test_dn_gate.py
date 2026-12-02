# 수정(2026-11-26): 사용자 지시 "DN 관문" — DN 복원 코드 시험(새 파일). 모두 GPU 앞의 값싼 검사.
#   T1 get_dn_anchors 모양·정답·유효 규칙·잡음 범위(합성, CPU)
#   T2 update_dn 시간 정답: ID 로 GT 전체에서 찾기·못 찾으면 음성·패딩·시간 마스크·Kt<K, Kt>K(합성, CPU)
#   T3 은행 상태 키에 dn_metas 포함(스트림 그룹 저장·복원 대상)
#   T4 (GPU) DN 계산 경로 = 부모 모듈의 det 구간 계산(gnn·temp_gnn·norm/ffn·qwen_attn 행별 동일) + 그룹 간 독립(그룹 g 를 바꿔도 다른 그룹 불변)
#   T5 (GPU, 실제 자료 3 연속 프레임) 누설 검사: 드롭아웃 0·결정적 DAF 에서 DN 켬/끔의 정합 쿼리 출력·정합 손실이 비트 동일,
#      시간 DN 이 2·3 번째 프레임에 실제로 켜지고(정답 2 벌) 캐시 모양·투영·손실 유한
#   사용: CUDA_VISIBLE_DEVICES=0 HIPAD_ALLOW_GPU0=1 HIPAD_DAF_DETERMINISTIC=1 PYTHONPATH=. python tools/verify_dn/test_dn_gate.py [--cpu_only]
import argparse
import copy
import random
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())
import tools.det_dn_register  # noqa: F401,E402

from projects.mmdet3d_plugin.models.decoder.denoising.target_dn import SparseBox3DTargetDN, CLS_NEG, CLS_PAD  # noqa: E402
from projects.mmdet3d_plugin.models.decoder.denoising.bank_dn import DNInstanceBank  # noqa: E402
from projects.mmdet3d_plugin.models.decoder.temporal_bank.stream_state import bank_state_keys  # noqa: E402

CFG_ON = "configs/nuscenes/v2_teacher/stage1/dn_gate/arm_on.py"
FAIL = []
RAW_ITEMS = []   # batches() 가 만든 표본(프레임별 리스트) — T6 이 bs=1 배치로 다시 묶는다


def check(name, ok, msg=""):
    print(("PASS " if ok else "FAIL ") + name + (f" — {msg}" if msg else ""))
    if not ok:
        FAIL.append(name)


def make_sampler(G=5, Gt=3, neg=True):
    scale = [2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    return SparseBox3DTargetDN(num_dn_groups=G, num_temp_dn_groups=Gt, dn_noise_scale=scale, max_dn_gt=32, add_neg_dn=neg,
                               cls_weight=2.0, box_weight=0.25, reg_weights=[2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0, 0, 0, 0])


def rand_gt(n, gen):
    box = torch.cat([torch.rand(n, 3, generator=gen) * 40 - 20, torch.rand(n, 3, generator=gen) * 3 + 0.5,
                     torch.rand(n, 1, generator=gen) * 6.28 - 3.14, torch.rand(n, 2, generator=gen) * 4 - 2], dim=1)
    return torch.randint(0, 10, (n,), generator=gen), box


def t1():
    gen = torch.Generator().manual_seed(0)
    s = make_sampler()
    ns = [7, 0, 40]   # 표본 3 개: 보통·GT 없음·max_dn_gt(32) 넘음
    cls, box, ids = [], [], []
    for n in ns:
        c, b = rand_gt(n, gen)
        cls.append(c); box.append(b); ids.append(torch.randperm(1000, generator=gen)[:n])
    torch.manual_seed(1)
    dn = s.get_dn_anchors(cls, box, ids)
    M = 32
    K = 2 * M
    check("T1 K", dn["K"] == K, f"K={dn['K']}")
    check("T1 모양", tuple(dn["anchor"].shape) == (3, 5 * K, 10) and tuple(dn["cls_target"].shape) == (3, 5 * K))
    for b, n in enumerate(ns):
        nn_ = min(n, M)
        c = dn["cls_target"][b].reshape(5, K)
        v = dn["valid"][b].reshape(5, K)
        ok = all(int((c[g] >= 0).sum()) == nn_ for g in range(5))
        check(f"T1 표본{b} 그룹당 양성 = GT 수 {nn_}", ok, str([(c[g] >= 0).sum().item() for g in range(5)]))
        ok = all(int(v[g].sum()) == 2 * nn_ for g in range(5))
        check(f"T1 표본{b} 그룹당 유효 = 2×GT", ok, str([v[g].sum().item() for g in range(5)]))
        ok = bool(((c == CLS_NEG) | (c >= 0) | ~v).all()) and bool((~v | (c != CLS_PAD)).all())
        check(f"T1 표본{b} 유효 ⇔ 양성·음성, 패딩은 무효", ok)
        if nn_:
            # 양성 정답은 실제 GT 상자(부호화) 중 하나이고 ID 도 그 GT 의 것
            enc = s.encode_reg_target([box[b][:M]])[0]
            pos = (dn["cls_target"][b] >= 0).nonzero().flatten()
            tg = dn["reg_target"][b][pos]
            d = (tg[:, None] - enc[None]).abs().sum(-1)
            j = d.argmin(1)
            check(f"T1 표본{b} 양성 정답 = GT", bool((d.min(1).values < 1e-5).all()))
            check(f"T1 표본{b} 양성 라벨·ID 일치", bool((dn["cls_target"][b][pos] == cls[b][:M][j]).all())
                  and bool((dn["id_target"][b][pos] == ids[b][:M][j]).all()))
            # 양성 쪽 잡음(앞 절반)은 척도 안
            a = dn["anchor"][b].reshape(5, K, 10)[:, :nn_]
            ref = enc[None].expand(5, -1, -1)
            sc = torch.tensor(s.dn_noise_scale)
            check(f"T1 표본{b} 양성 잡음 |n| ≤ 척도", bool(((a - ref).abs() <= sc + 1e-5).all()))
            an = dn["anchor"][b].reshape(5, K, 10)[:, M:M + nn_]
            dd = (an - ref).abs() / sc
            check(f"T1 표본{b} 음성 잡음 1 ≤ |n|/척도 ≤ 2", bool(((dd >= 1 - 1e-5) & (dd <= 2 + 1e-5)).all()))
    check("T1 GT 없음 → None", s.get_dn_anchors([torch.zeros(0, dtype=torch.long)], [torch.zeros(0, 9)], [torch.zeros(0, dtype=torch.long)]) is None)
    return s, dn, cls, box, ids


def t2(s, dn, cls, box, ids):
    B, K, G, Gt = 3, dn["K"], 5, 3
    C = 8
    gen = torch.Generator().manual_seed(2)
    for Kt in (K - 6, K + 6):
        feat_t = torch.randn(B, Gt, Kt, C, generator=gen)
        anc_t = torch.randn(B, Gt, Kt, 11, generator=gen)
        cls_t = torch.full((B, Gt, Kt), CLS_PAD, dtype=torch.long)
        val_t = torch.zeros(B, Gt, Kt, dtype=torch.bool)
        id_t = torch.full((B, Gt, Kt), -1, dtype=torch.long)
        # 표본 0: 양성 3 개(ID 0 → 현 GT 의 idx 0, 하나는 사라진 ID 99999), 음성 2 개, 나머지 패딩
        # 표본 2: 현 GT 가 40 개 — 잘린 목록(32) 밖 GT(idx 35) 의 ID 를 가진 캐시 양성 → [고침1] 로 양성이어야 함
        cls_t[0, 0, 0], val_t[0, 0, 0], id_t[0, 0, 0] = 4, True, ids[0][0]
        cls_t[0, 0, 1], val_t[0, 0, 1], id_t[0, 0, 1] = 2, True, 99999
        cls_t[0, 1, 0], val_t[0, 1, 0], id_t[0, 1, 0] = 1, True, ids[0][3]
        cls_t[0, 0, 2], val_t[0, 0, 2] = CLS_NEG, True
        cls_t[0, 2, 5], val_t[0, 2, 5] = CLS_NEG, True
        cls_t[2, 0, 0], val_t[2, 0, 0], id_t[2, 0, 0] = 0, True, ids[2][35]
        temp = dict(feat=feat_t, anchor=anc_t, cls=cls_t, valid=val_t, id=id_t)
        mask = torch.tensor([True, False, True])
        cur_feat = torch.randn(B, G * K, C, generator=gen)
        cur_anc = torch.randn(B, G * K, 11, generator=gen)
        full = s.encode_full_gt(cls, box, ids, torch.device("cpu"))
        f, a, r, c, v, i = s.update_dn(dn, cur_feat, cur_anc, temp, mask, full)
        f4, c4, v4, r4, i4 = f.reshape(B, G, K, C), c.reshape(B, G, K), v.reshape(B, G, K), r.reshape(B, G, K, 10), i.reshape(B, G, K)
        enc0 = s.encode_reg_target([box[0]])[0]
        enc2 = s.encode_reg_target([box[2]])[0]
        tag = f"Kt={Kt}"
        check(f"T2 {tag} 모양", tuple(f.shape) == (B, G * K, C) and tuple(a.shape) == (B, G * K, 11))
        check(f"T2 {tag} 양성 ID 일치 → 현 GT 상자·라벨", torch.allclose(r4[0, 0, 0], enc0[0]) and int(c4[0, 0, 0]) == int(cls[0][0])
              and torch.allclose(r4[0, 1, 0], enc0[3]) and int(c4[0, 1, 0]) == int(cls[0][3]))
        check(f"T2 {tag} 사라진 ID → 음성(유효)", int(c4[0, 0, 1]) == CLS_NEG and bool(v4[0, 0, 1]) and int(i4[0, 0, 1]) == -1)
        check(f"T2 {tag} 캐시 음성 유지", int(c4[0, 0, 2]) == CLS_NEG and bool(v4[0, 0, 2]) and int(c4[0, 2, 5]) == CLS_NEG)
        check(f"T2 {tag} [고침1] 잘린 목록 밖 GT 도 양성", int(c4[2, 0, 0]) == int(cls[2][35]) and torch.allclose(r4[2, 0, 0], enc2[35]))
        check(f"T2 {tag} 캐시 특징 사용(앞 Gt 그룹)", torch.equal(f4[0, :Gt, :min(K, Kt)], feat_t[0, :, :min(K, Kt)]))
        if Kt < K:
            check(f"T2 {tag} 패딩 무효·cls -1·id -1", (not bool(v4[0, :Gt, Kt:].any())) and bool((c4[0, :Gt, Kt:] == CLS_PAD).all())
                  and bool((i4[0, :Gt, Kt:] == -1).all()) and bool((f4[0, :Gt, Kt:] == 0).all()))
        cf = cur_feat.reshape(B, G, K, C)
        check(f"T2 {tag} 시간 마스크 False 표본 = 현재 그대로", torch.equal(f4[1], cf[1]) and torch.equal(c4[1], dn["cls_target"][1].reshape(G, K)))
        check(f"T2 {tag} 시간 아닌 그룹 = 현재 그대로", torch.equal(f4[:, Gt:], cf[:, Gt:])
              and torch.equal(c4[:, Gt:], dn["cls_target"].reshape(B, G, K)[:, Gt:]))
    # cache_dn
    torch.manual_seed(3)
    cache = s.cache_dn(f, a, c, v, i, K)
    check("T2 cache 모양", tuple(cache["feat"].shape) == (B, Gt, K, C) and tuple(cache["id"].shape) == (B, Gt, K)
          and not cache["feat"].requires_grad)
    # 중복 ID 는 멈춤
    try:
        s.encode_full_gt([torch.tensor([1, 2])], [torch.rand(2, 9)], [torch.tensor([5, 5])], torch.device("cpu"))
        check("T2 중복 ID 정지", False)
    except RuntimeError:
        check("T2 중복 ID 정지", True)


def t3():
    keys = bank_state_keys(DNInstanceBank(num_anchor=4, embed_dims=8, anchor=np.zeros((4, 11), np.float32), num_temp_instances=2))
    check("T3 dn_metas ∈ 은행 상태 키", "dn_metas" in keys, str(keys))


# ------------------------------------------------------------------ GPU
def build_model(cfg_path, G=1):
    from mmcv import Config
    from mmdet.models import build_detector
    cfg = Config.fromfile(cfg_path)
    import importlib
    importlib.import_module("projects.mmdet3d_plugin")
    cfg.model.head.onedecoder_head.num_stream_groups = G
    cfg.model.img_backbone.init_cfg = None
    model = build_detector(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
    model.init_weights()
    return cfg, model


def zero_dropout(model):
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0; n += 1
        for a in ("dropout", "attn_drop", "dropout_p", "drop_prob"):
            if isinstance(getattr(m, a, None), float) and getattr(m, a) > 0:
                setattr(m, a, 0.0); n += 1
    return n


def t4(head):
    torch.manual_seed(0)
    dev = torch.device("cuda")
    head.eval()
    B, Kq, C = 2, 20, 256
    G, K = 3, 6
    # gnn: 부모 SeparateAttention 의 det 출력(풀 = det X | map Y) == DN 경로(G=1, K=Kq)
    i = head.operation_order.index("gnn")
    layer = head.layers[i]
    X = torch.randn(B, Kq, C, device=dev); Xp = torch.randn(B, Kq, C, device=dev)
    Y = torch.randn(B, 7, C, device=dev); Yp = torch.randn(B, 7, C, device=dev)
    sel = layer.query_select
    secs = {m: 0 for m in sel}; secs["det"] = Kq; secs["map"] = 7
    cs = np.cumsum([0] + [secs[m] for m in sel])
    pool = torch.zeros(B, int(cs[-1]), C, device=dev); pos = torch.zeros_like(pool)
    di, mi = sel.index("det"), sel.index("map")
    pool[:, cs[di]:cs[di + 1]] = X; pos[:, cs[di]:cs[di + 1]] = Xp
    pool[:, cs[mi]:cs[mi + 1]] = Y; pos[:, cs[mi]:cs[mi + 1]] = Yp
    with torch.no_grad():
        ref = layer(pool, value=pool, query_pos=pos, num_anchor_cumsum=cs, fc_before=head.fc_before, fc_after=head.fc_after)
        s = head._dn_sep[i]
        out = head._dn_self_attn(layer.attns[s], layer.decouple_list[s], X, Xp, 1, Kq)
    check("T4 gnn DN 경로 = 부모 det 구간", torch.allclose(out, ref[:, cs[di]:cs[di + 1]], atol=1e-5),
          f"max {float((out - ref[:, cs[di]:cs[di + 1]]).abs().max()):.2e}")
    # 그룹 독립: 그룹 1 만 바꾸면 그룹 0·2 불변
    Z = torch.randn(B, G * K, C, device=dev); Zp = torch.randn(B, G * K, C, device=dev)
    Z2 = Z.clone(); Z2[:, K:2 * K] += torch.randn(B, K, C, device=dev)
    with torch.no_grad():
        o1 = head._dn_self_attn(layer.attns[s], layer.decouple_list[s], Z, Zp, G, K)
        o2 = head._dn_self_attn(layer.attns[s], layer.decouple_list[s], Z2, Zp, G, K)
    check("T4 그룹 간 독립(대각 마스크와 같음)", torch.equal(o1[:, :K], o2[:, :K]) and torch.equal(o1[:, 2 * K:], o2[:, 2 * K:])
          and not torch.equal(o1[:, K:2 * K], o2[:, K:2 * K]))
    # temp_gnn: 시간 키 있는 경우 — 부모 TemporalSeparateAttention det 출력 == DN 경로(같은 쿼리)
    j = head.operation_order.index("temp_gnn")
    tl = head.layers[j]
    T = torch.randn(B, 9, C, device=dev); Tp = torch.randn(B, 9, C, device=dev)
    tsecs = {m: 0 for m in sel}; tsecs["det"] = 9
    tcs = np.cumsum([0] + [tsecs[m] for m in sel])
    with torch.no_grad():
        ref = tl(pool, T, T, query_pos=pos, key_pos=Tp, num_anchor_cumsum=cs, num_temp_anchor_cumsum=tcs,
                 fc_before=head.fc_before, fc_after=head.fc_after)
        st = head._dn_sep[j]
        if tl.decouple_list[st]:
            out = head.fc_after(tl.attns[st](query=torch.cat([X, Xp], -1), key=torch.cat([T, Tp], -1),
                                              value=head.fc_before(T), query_pos=None, key_pos=None))
        else:
            out = tl.attns[st](query=X, key=T, value=T, query_pos=Xp, key_pos=Tp)
    check("T4 temp_gnn DN 경로 = 부모 det 구간", torch.allclose(out, ref[:, cs[di]:cs[di + 1]], atol=1e-5))
    # qwen_attn: 행별 — DN 행(오프셋 0, 검출 게이트) = 풀의 det 행
    q = head.qwen_token_attn
    if q is not None:
        L = 30
        qh = torch.randn(B, L, 1536, device=dev).to(torch.bfloat16)
        qt = torch.randint(0, 7, (B, L), device=dev)
        full = torch.randn(B, int(q.seg_bounds[-1]) + 10, C, device=dev)
        with torch.no_grad():
            kv, kt = q.project_kv(qh, qwen_type=qt, dtype=full.dtype)
            r_full = q(full, qh, None, layer_idx=2, kv=kv, mask_all_valid=True, qwen_type=kt)
            r_part = q(full[:, :Kq], qh, None, layer_idx=2, kv=kv, mask_all_valid=True, qwen_type=kt)
        check("T4 qwen_attn 행별 동일(검출 게이트)", torch.allclose(r_part, r_full[:, :Kq], atol=1e-5))
    head.train()


def batches(cfg, n_frames=3, bs=2):
    from mmcv.parallel import collate
    from projects.mmdet3d_plugin.models.loader.builder import custom_build_dataset
    tcfg = copy.deepcopy(cfg.data.train)
    for t in tcfg.pipeline:   # 시험은 스트림 그룹 1(샘플러 없이 직접 색인) — 샘플러가 붙이는 stream_group 키만 뺀다
        if t["type"] == "Collect":
            t["meta_keys"] = [k for k in t["meta_keys"] if k != "stream_group"]
    ds = custom_build_dataset(tcfg)
    # 같은 장면 연속 프레임 bs 개 시퀀스(장면 2 개의 앞 n_frames 프레임)
    scenes = []
    for i, x in enumerate(ds.data_infos):
        if i == 0 or x["scene_token"] != ds.data_infos[i - 1]["scene_token"]:
            scenes.append(i)
        if len(scenes) == bs:
            break
    out = []
    np.random.seed(0)
    for f in range(n_frames):
        items = [ds[s + f] for s in scenes]
        out.append(collate(items, samples_per_gpu=bs))
        RAW_ITEMS.append(items)
    return out


def run_seq(model, data_list, dn_on):
    from mmcv.parallel import scatter
    head = model.head.onedecoder_head
    head.dn_enabled = dn_on
    for b in ("det", "map", "ego", "plan"):
        getattr(head, f"{b}_instance_bank").reset()
    cap = {}
    h = head.register_forward_hook(lambda m, i, o: cap.__setitem__("o", o))
    res = []
    for d in data_list:
        data = scatter(copy.deepcopy(d), [0])[0]
        torch.manual_seed(123); np.random.seed(123); random.seed(123)   # 모델 안 난수(GridMask 등 numpy 포함)
        losses = model.forward_train(**data)
        o = cap["o"]
        res.append(dict(losses={k: v.detach().clone() for k, v in losses.items() if torch.is_tensor(v)},
                        det_cls=[x.detach().clone() for x in o[0]["classification"]],
                        det_pred=[x.detach().clone() for x in o[0]["prediction"]],
                        map_pred=[x.detach().clone() for x in o[1]["prediction"]],
                        ego=[x.detach().clone() for x in o[2]["status"] if x is not None],
                        plan=[x.detach().clone() for x in o[3]["prediction"]],
                        dn=o[0].get("dn"),
                        dn_cache=None if head.det_instance_bank.dn_metas is None else
                        {k: tuple(v.shape) for k, v in head.det_instance_bank.dn_metas.items()}))
        model.zero_grad(set_to_none=True)
    h.remove()
    return res


def t5():
    os.environ.setdefault("HIPAD_DAF_DETERMINISTIC", "1")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cfg, model = build_model(CFG_ON, G=1)
    model.cuda().train()
    nd = zero_dropout(model)
    print(f"드롭아웃 0 으로: {nd} 곳")
    head = model.head.onedecoder_head
    t4(head)
    data = batches(cfg)
    off0 = run_seq(model, data, False)
    off = run_seq(model, data, False)
    det_ok = all(torch.equal(x, y) for a, b in zip(off0, off) for k in ("det_cls", "det_pred", "map_pred", "ego", "plan")
                 for x, y in zip(a[k], b[k]))
    check("T5 사전: DN 끔 두 번 실행 비트 동일(결정성)", det_ok,
          " ".join(f"{k}:{max(float((x - y).abs().max()) for x, y in zip(off0[0][k], off[0][k])):.1e}"
                   for k in ("det_cls", "det_pred", "map_pred", "plan")))
    on = run_seq(model, data, True)
    for f, (a, b) in enumerate(zip(on, off)):
        same = all(torch.equal(x, y) for k in ("det_cls", "det_pred", "map_pred", "ego", "plan") for x, y in zip(a[k], b[k]))
        check(f"T5 프레임{f} 정합 쿼리 출력 DN 켬=끔(비트)", same)
        ka = {k for k in a["losses"] if "_dn_" not in k}
        check(f"T5 프레임{f} 정합 손실 키 같음", ka == set(b["losses"]), str(set(b["losses"]) ^ ka))
        same_l = all(torch.equal(a["losses"][k], b["losses"][k]) for k in ka & set(b["losses"]))
        check(f"T5 프레임{f} 정합 손실 DN 켬=끔(비트)", same_l)
        dnl = {k: float(v) for k, v in a["losses"].items() if "_dn_" in k}
        check(f"T5 프레임{f} DN 손실 12 키·유한", len(dnl) == 12 and all(np.isfinite(v) for v in dnl.values()),
              " ".join(f"{k.replace('det_loss_', '')}={v:.3f}" for k, v in sorted(dnl.items())))
        nt = len(a["dn"]["targets"]) if a["dn"] else 0
        check(f"T5 프레임{f} 시간 DN 정답 벌 수 = {1 if f == 0 else 2}", nt == (1 if f == 0 else 2), f"{nt}")
        print(f"   프레임{f} DN 캐시 모양 {a['dn_cache']}, 그룹당 K={a['dn']['targets'][0]['cls'].shape[1] // 5}")
        if f > 0 and nt == 2:
            t = a["dn"]["targets"][1]
            Bq = t["cls"].shape[0]
            c = t["cls"].reshape(Bq, 5, -1)
            print(f"   프레임{f} 시간 그룹 양성 {int((c[:, :3] >= 0).sum())} / 유효 {int(t['valid'].reshape(Bq, 5, -1)[:, :3].sum())}"
                  f", 비시간 그룹 양성 {int((c[:, 3:] >= 0).sum())}")


def run_steps(model, steps):
    """steps: [(collate 된 배치, stream_group 또는 None, 시드)] 를 차례로. 각 단계의 정합 det 출력·DN 출력·DN 캐시를 돌려준다."""
    from mmcv.parallel import scatter
    head = model.head.onedecoder_head
    head.dn_enabled = True
    head._stream_states = None
    for b in ("det", "map", "ego", "plan"):
        getattr(head, f"{b}_instance_bank").reset()
    cap = {}
    h = head.register_forward_hook(lambda m, i, o: cap.__setitem__("o", o))
    res = []
    for d, k, sd in steps:
        data = scatter(copy.deepcopy(d), [0])[0]
        if k is not None:
            for m in data["img_metas"]:
                m["stream_group"] = k
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        model.forward_train(**data)
        o = cap["o"]
        dn = o[0]["dn"]
        res.append(dict(det=[x.detach().clone() for x in o[0]["prediction"]],
                        dnp=[x.detach().clone() for x in dn["prediction"]], nt=len(dn["targets"]),
                        cache={kk: v.detach().clone() for kk, v in head.det_instance_bank.dn_metas.items()}))
        model.zero_grad(set_to_none=True)
    h.remove()
    return res


def t6(cfg):
    """스트림 그룹 2 개를 섞어(A0,B0,A1,B1,A2) 돌린 결과 = 각 시퀀스를 따로(G=1) 돌린 결과. 시드는 (시퀀스, 프레임)마다 같게."""
    _, model = build_model(CFG_ON, G=2)
    model.cuda().train(); zero_dropout(model)
    RAW_ITEMS.clear()
    data = batches(cfg, n_frames=3, bs=2)
    from mmcv.parallel import collate
    A = [collate([it[0]], samples_per_gpu=1) for it in RAW_ITEMS]
    B = [collate([it[1]], samples_per_gpu=1) for it in RAW_ITEMS]
    mixed = run_steps(model, [(A[0], 0, 10), (B[0], 1, 20), (A[1], 0, 11), (B[1], 1, 21), (A[2], 0, 12)])
    head = model.head.onedecoder_head
    head.num_stream_groups = 1
    soloA = run_steps(model, [(A[0], None, 10), (A[1], None, 11), (A[2], None, 12)])
    soloB = run_steps(model, [(B[0], None, 20), (B[1], None, 21)])
    head.num_stream_groups = 2
    pairs = [(mixed[0], soloA[0]), (mixed[1], soloB[0]), (mixed[2], soloA[1]), (mixed[3], soloB[1]), (mixed[4], soloA[2])]
    for j, (m, s) in enumerate(pairs):
        ok = all(torch.equal(x, y) for x, y in zip(m["det"], s["det"])) and all(torch.equal(x, y) for x, y in zip(m["dnp"], s["dnp"])) \
            and m["nt"] == s["nt"] and all(torch.equal(m["cache"][kk], s["cache"][kk]) for kk in s["cache"])
        check(f"T6 단계{j} 스트림 그룹 섞음 = 따로(정합·DN 출력·DN 캐시 비트, 시간 정답 {m['nt']}벌)", ok)
    # 배치 크기 변화 → 은행 초기화 → DN 캐시도 지워짐
    head.num_stream_groups = 1
    run_steps(model, [(data[0], None, 1)])   # bs=2 캐시(DN 캐시 포함)를 만든다
    check("T6 bs=2 DN 캐시 있음", head.det_instance_bank.dn_metas is not None)
    from mmcv.parallel import scatter
    bank = head.det_instance_bank
    d1 = scatter(copy.deepcopy(A[1]), [0])[0]
    bank.get(1, d1)
    check("T6 배치 크기 변화 → DN 캐시 None", bank.dn_metas is None)
    head.num_stream_groups = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu_only", action="store_true")
    a = ap.parse_args()
    s, dn, cls, box, ids = t1()
    t2(s, dn, cls, box, ids)
    t3()
    if not a.cpu_only:
        t5()
        from mmcv import Config
        t6(Config.fromfile(CFG_ON))
    print("\n결과:", "모두 통과" if not FAIL else f"실패 {len(FAIL)}: {FAIL}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
