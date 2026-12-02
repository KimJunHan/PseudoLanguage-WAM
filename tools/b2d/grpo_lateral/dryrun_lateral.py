# 수정(2026-11-24): B2D GRPO 횡 항 체인 건식 실행(CHAIN_DRYRUN=1) 본체 — 새 파일. CPU 만, 파일 생성 없음(임시 폴더는 끝나면 지움).
"""(1) 설정 구성: grpo_lateral/{full_s0,b1_s0} 를 학습 루프 로더로 읽어 기존 grpo/{full_s0,b1_s0} 와 다른 키가 lat_d0·prog_sym 둘뿐인지 확인,
    모델 config(MODEL_CFG) 정적 검사(기존 체인과 같은 단언).
(2) 보상: 학습 루프와 같은 LateralScorer(spawn 2 작업자)로 작은 CPU 묶음(합성 2 장면, 48 + M·G 후보)을 채점 → scene_advantage·cls_target.
(3) 개방루프 횡 지표 도구: 합성 results 목록으로 metric_from_results, 가짜 JSON 으로 decide 왕복.
사용: CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/grpo_lateral/dryrun_lateral.py <MODEL_CFG>
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(os.path.abspath(__file__)).parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "grpo"))
sys.path.insert(0, str(HERE.parent))


def step_config(mcfg):
    from mmcv import Config
    import train_loop_lateral as TLL
    for r in ("full_s0", "b1_s0"):
        g = TLL.load_grpo_lateral(f"configs/b2d/v2_teacher/grpo_lateral/{r}.py", [], False)
        o = dict(TLL.TL.GRPO_DEFAULT); o.update(Config.fromfile(f"configs/b2d/v2_teacher/grpo/{r}.py").grpo)
        diff = {k for k in set(g) | set(o) if g.get(k) != o.get(k)}
        assert diff == {"lat_d0", "prog_sym"}, diff
        assert g["lat_d0"] == 1.0 and g["prog_sym"] is True and g["bc_target"] == "sft" and g["accum"] == 4 and g["micro_batch"] == 8
        print(f"[설정] {r}: 기존 대비 다른 키 = {sorted(diff)}, lat_d0 {g['lat_d0']}, prog_sym {g['prog_sym']}, steps {g['steps']}, lr {g['lr']}, seed {g['seed']}")
    m = Config.fromfile(mcfg, import_custom_modules=False)
    dh = m.model.head.onedecoder_head
    assert dh.type == "SparseOneDecoderB2DSFT" and dh.get("plan_sft_key_multi"), dh.type
    assert m.data.train.ann_file.endswith("_train.pkl"), m.data.train.ann_file
    print(f"[설정] 모델 config {mcfg}: 디코더 {dh.type}, train {m.data.train.ann_file}")
    return TLL


def step_reward(TLL):
    import b2d_advantage as AD
    import b2d_policy as PO
    M, G = 4, 8
    TLL.LateralScorer.d0 = 1.0
    TLL.LateralScorer.prog_sym = True
    sc = TLL.LateralScorer(2)
    try:
        rng = np.random.default_rng(0)
        frames = []
        for k, gt in enumerate([np.stack([np.zeros(6), 2.0 * np.arange(1, 7)], -1),
                                np.array([[0, 2], [0.5, 4], [1.5, 6], [2.5, 8], [3.0, 10], [3.0, 12]], float)]):
            mu48 = gt[None] + rng.normal(0, 0.4, (48, 6, 2))
            top = PO.top_modes(rng.normal(size=48), M)
            cands, E, eta = PO.policy_candidates(mu48, top, f"tok{k}", PO.sigma_table(0.5), 0, 0, G)
            box = np.array([[5.0, 6.0, 0, 2, 4, 1.5, -np.pi / 2, 0, 0]], np.float32)
            attr = np.zeros((1, 34), np.float32); attr[0, 12:18] = 1; attr[0, 27] = 14
            frames.append(dict(tok=f"tok{k}", cands=cands, gt=gt, boxes=box, attr=attr, mu48=mu48, top=top, E=E, eta=eta))
        futs = sc.submit((0, 0), [{k: f[k] for k in ("tok", "cands", "gt", "boxes", "attr")} for f in frames])
        res = {}
        for fu in futs:
            res.update(fu.result()["out"])
        for f in frames:
            o = res[f["tok"]]
            r = AD.scene_advantage(o, M, G, f["mu48"], f["gt"], "Full")
            assert len(o["r"]) == 48 + M * G and np.all((o["r"] >= 0) & (o["r"] <= 1))
            print(f"[보상] {f['tok']}: r 평균 {o['r'].mean():.3f}(기존 {o['r_base'].mean():.3f}), 횡 평균 {o['lat_mean'].mean():.3f} m, "
                  f"단계 {r['stage'].tolist()}, cls 목표 최대 {r['cls_target'].max():.3f}")
        step_finish_mb(TLL, frames, res, M, G)
    finally:
        sc.close()


def step_finish_mb(TLL, frames, res, M, G):
    """학습 루프 LateralTrainer.finish_mb(→ 기존 Trainer.finish_mb)를 CPU 텐서로 한 번 돌린다: 손실 유한, μ 기울기 존재, 횡 감시 버퍼 기록."""
    import torch
    import b2d_policy as PO
    tr = object.__new__(TLL.LateralTrainer)
    tr.torch = torch
    tr.B, tr.accum, tr.M, tr.G = len(frames), 1, M, G
    tr.g = dict(TLL.TL.GRPO_DEFAULT, lat_d0=1.0, prog_sym=True)
    tr.variant, tr.rl, tr.step, tr.mu_ref = "Full", True, 0, None
    tr.sig, tr.sigma_ref = PO.sigma_table(0.5), 0.15
    tr.stats = dict(dup_tokens=0, frames_bc_only=0, frames_rl=0, static_modes=0)
    tr._lat_buf = []
    mu48 = torch.tensor(np.stack([f["mu48"] for f in frames]), dtype=torch.float32, requires_grad=True)
    torch.manual_seed(0)
    sel = torch.randn(len(frames), 48, requires_grad=True)
    pm = dict(k=0, sel=sel, mu48=mu48, L_bc=None, mu_np=mu48.detach().double().numpy(), sel_np=sel.detach().double().numpy(),
              frames=[dict(b=b, tok=f["tok"], top=f["top"], gt=f["gt"], E=f["E"], eta=f["eta"]) for b, f in enumerate(frames)],
              N=len(frames) * M * G)
    # spat-2m 사본: 실제 plan_bundle 감싸기로 만든다(가짜 디코더 출력, temp 2hz·spat 2m 두 묶음)
    import types
    B = len(frames)
    temp = torch.diff(torch.cat([torch.zeros(B, 48, 1, 2), mu48.detach()], 2), dim=2).reshape(B, 48, 12)
    spat = temp * 0.9
    pdec = types.SimpleNamespace(num_group=2, anchor_types=[TLL.TL.RO.EVAL_TYPE, TLL.TL.RO.SEL_TYPE])
    det = types.SimpleNamespace(head=types.SimpleNamespace(onedecoder_head=types.SimpleNamespace(plan_decoder=pdec)))
    outs = [None, None, None, dict(prediction=[torch.cat([temp, spat], 2)], classification=[torch.cat([sel.detach()[..., None]] * 2, 2)]), None]
    s_, mu_ = TLL._plan_bundle_with_spat(det, outs)
    assert torch.allclose(mu_, mu48.detach(), atol=1e-5) and torch.equal(s_, sel.detach())
    pm["spat_np"] = TLL._SPAT.pop("spat")
    assert pm["spat_np"].shape == (B, 48, 6, 2) and np.allclose(pm["spat_np"], 0.9 * pm["mu_np"], atol=1e-5)
    terms, rec = tr.finish_mb(pm, res, False)
    tot = sum(terms.values())
    tot.backward()
    assert torch.isfinite(tot) and mu48.grad is not None and torch.isfinite(mu48.grad).all() and mu48.grad.abs().sum() > 0
    assert len(tr._lat_buf) == len(frames)
    a = np.asarray(tr._lat_buf)
    assert np.isfinite(a[:, [0, 1, 2, 4]]).all(), a
    print(f"[학습 루프] finish_mb: 손실 항 {sorted(terms)} = {float(tot):.4g}, |∇μ| {float(mu48.grad.norm()):.3g}, "
          f"단계 {rec['stage']}, 배포 횡 temp {a[:, 0].mean():.3f} m · spat {a[:, 2].mean():.3f} m, 끝점 비 {np.nanmedian(a[:, 3]):.3f}, "
          f"진행 비 {np.median(a[:, 4]):.3f}")


def step_metric_tool():
    sys.path.insert(0, str(ROOT / "tools" / "b2d"))
    import lateral_openloop_b2d as LO
    rng = np.random.default_rng(1)
    res = []
    for i in range(4200):
        off = 0.2 if i % 2 else 0.8                      # 중심선 x = off(자차 기준), 경로 x = 0
        cl = np.stack([np.full(20, off), np.linspace(-10, 30, 20)], -1)
        sp = np.stack([rng.normal(0, 0.01, 10), 2.0 * np.arange(1, 11)], -1)
        res.append(dict(img_bbox=dict(scores=np.array([0.9, 0.9]), labels=np.array([3, 0]), vectors=[cl, cl + 5],
                                      plan_spat_2m=sp, plan_speed_5hz=np.stack([np.zeros(15), np.linspace(1, 15, 15)], -1))))
    m = LO.metric_from_results(res)
    assert abs(m["lat6_mean"] - 0.2) < 0.05 and abs(m["lat12_mean"] - 0.2) < 0.05 and 1800 < m["n"] < 2200, m   # 0.8 m 표본은 제외;
    #   허용 0.05 m = 원 분석식의 이산화(선분당 10 점, 이 합성 중심선은 점 간격 약 0.23 m) 오차
    print(f"[지표 도구] 합성 results: n {m['n']}/{m['n_sampled']}, 6 m {m['lat6_mean']:.3f}, 12 m {m['lat12_mean']:.3f}")
    # GT 경로 지표·GT 검사(합성): 직선 GT 12 m, 계획 = GT + 횡 0.3 m, 끝 1.2 배(지나침), 표본 하나는 정지 계획
    GT = np.stack([np.stack([np.zeros(6), 2.0 * np.arange(1, 7)], -1)] * 6); VAL = np.array([1, 1, 1, 1, 1, 0], bool)
    r2 = []
    for i in range(6):
        pt = GT[i] * [1, 1.2] + [0.3, 0] if i != 3 else np.zeros((6, 2))
        r2.append(dict(img_bbox=dict(plan_temp_2hz=pt, plan_spat_2m=pt), metric_results=dict(
            fut_valid_flag=bool(VAL[i]), plan_L2_3s=float(np.linalg.norm(pt - GT[i], axis=1).mean()))))
    LO.check_gt(r2, GT, VAL)
    gm = LO.gt_metrics(r2, GT, VAL)
    assert gm["gtD_n"] == 5 and abs(gm["gtD_temp_mean"] - 0.3 * 4 / 5) < 1e-9, gm      # 유효 5 개 중 4 개 0.3 m, 정지 계획(원점)은 경로 위 0
    assert abs(gm["endratio_median"] - 1.2) < 1e-3 and abs(gm["stop_rate"] - 0.2) < 1e-12, gm
    bad = [dict(r) for r in r2]; bad[0] = dict(img_bbox=r2[0]["img_bbox"], metric_results=dict(fut_valid_flag=True, plan_L2_3s=9.0))
    try:
        LO.check_gt(bad, GT, VAL); raise AssertionError("GT 검사가 L2 불일치를 놓쳤다")
    except SystemExit:
        pass
    print(f"[지표 도구] GT 경로 합성: D temp {gm['gtD_temp_mean']:.3f} m, 끝점 비 중앙값 {gm['endratio_median']:.3f}, 정지율 {gm['stop_rate']:.2f}, "
          f"L2 불일치 검출 OK")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        base = dict(lat6_mean=0.53, lat12_mean=1.37, gtD_temp_mean=0.195, gtD_spat_mean=0.205, endratio_median=0.991,
                    endratio_gt1_1=0.228, stop_rate=0.0094, idx=[1, 2, 3], d6=[0.5, 0.5, 0.6], d12=[1, 1, 2])
        newm = dict(base, lat6_mean=0.50, lat12_mean=1.30, gtD_temp_mean=0.19, gtD_spat_mean=0.20, endratio_median=0.98,
                    endratio_gt1_1=0.20, stop_rate=0.019, idx=[2, 3, 4])
        for nm, v in (("new", newm), ("sft", base), ("grpo", dict(base, lat6_mean=0.60))):
            (td / f"{nm}.json").write_text(json.dumps(v))
        for nm, l2, col in (("new_plan", 0.95, 0.13), ("grpo_plan", 0.987, 0.1347)):
            (td / f"{nm}.json").write_text(json.dumps(dict(plan_L2_avg=l2, plan_obj_box_col_avg_pct=col)))
        cmd = [sys.executable, str(ROOT / "tools/b2d/lateral_openloop_b2d.py"), "decide", "--new", str(td / "new.json"), "--sft", str(td / "sft.json"),
               "--grpo", str(td / "grpo.json"), "--new-plan", str(td / "new_plan.json"), "--grpo-plan", str(td / "grpo_plan.json"),
               "--out", str(td / "v.json")]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        v = json.loads((td / "v.json").read_text())
        assert v["verdict"] == "pass" and v["centerline_intersection_report_only"]["n"] == 2, v
        for k, val in (("stop_rate", 0.0195), ("endratio_gt1_1", 0.23), ("gtD_spat_mean", 0.21)):
            (td / "new.json").write_text(json.dumps(dict(newm, **{k: val})))
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            assert json.loads((td / "v.json").read_text())["verdict"] == "fail", k
        (td / "new.json").write_text(json.dumps(newm))
        (td / "new_plan.json").write_text(json.dumps(dict(plan_L2_avg=0.99, plan_obj_box_col_avg_pct=0.13)))
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        assert json.loads((td / "v.json").read_text())["verdict"] == "fail"
    print("[지표 도구] decide 왕복: 통과·미달 둘 다 올바름")


def main():
    os.chdir(ROOT)
    TLL = step_config(sys.argv[1])
    step_reward(TLL)
    step_metric_tool()
    print("dryrun_lateral: 통과")


if __name__ == "__main__":
    main()
