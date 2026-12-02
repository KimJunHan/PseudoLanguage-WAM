# 수정(2026-11-28): 사용자 결정(11-28) "언어 조건 Gaussian" 사후 탐침 관문용 기록 도구 — 새 파일. 설계·사전 등록: docs/lang_cond_gaussian_20261128.md §0.
"""고정된 이전 최종 모델(MCMC SFT 시드 EMA)로 train 부분집합(scene_stride 4)을 추론하면서, tools/select_splat_rescore.py dump 와 **같은 경로·같은 기록**
(cmd_rec: 계획 16 모드 logit·궤적, 검출 앵커·확신도, 모션 점수·누적 변위)에 물체별 질의 특징을 더해 기록한다.

물체(확신도 ≥ 0.15, rescore 와 같은 문턱)마다
  f      : 최종 검출 인스턴스 특징 det_output["instance_feature"] (256) — 모션 질의 motion_query = mode_query + (f + anchor_embed) 의 물체 몫.
           디코더 6 계층의 언어 융합(F + g⊙A)을 이미 거친 "언어 융합 질의".
  r_lang : 마지막 qwen_attn 계층에서 그 물체 행의 교차 어텐션 판독 A = attn(F, KV(교사 토큰)) (게이트 곱 전, 256).
           디코더가 실제로 쓴 값인지 첫 표본들에서 (out − F) = g ⊙ A 로 검사한다(어긋나면 멈춤).
  r_mask : 같은 계층·같은 F·같은 모듈로 교사 토큰을 0 으로 바꾼 판독 A₀ = attn(F, KV(0)) — 지도 관문 teacher_mode="mask" 와 같은 규약
           (K·V 가 표본과 무관 → 판독은 학생 질의만의 함수, 언어 정보 0). 디코더 forward 에는 쓰지 않는다(옆에서만 계산).
  det_cls: 검출 클래스 확률(sigmoid, 10).
디코더·계획·rescore 출력은 바꾸지 않는다(감싼 함수는 원래 forward 를 먼저 부르고 그 값을 그대로 돌려준다).
--ref_dump 를 주면 cmd_rec·plan 을 기존 select_splat_rescore 기록과 표본마다 비교한다(같은 체크포인트·같은 결정적 규약이어야 같은 값).

사용(GPU — 사용자 승인 뒤에만):
  HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=<g> LCG_ALLOW_GPU=<g> PYTHONPATH=. python tools/lang_cond_gaussian/dump_query_feats.py \
      configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py <ckpt> --out <dir> --scene_stride 4 \
      --ref_dump results/eval_prevfinal_m0_ema_det_sel/splat_rescore_trainsel/dump.pt \
      --cfg-options model.head.onedecoder_head.plan_decoder.rescore_mode=box
"""
import argparse
import functools
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

SCORE_THRESH = 0.15


def install_readout_hook(mod, n_det, state):
    """QwenTokenAttn 인스턴스 mod 의 forward 를 감싼다. 원래 forward 값을 그대로 돌려주고, row_offset 0 이고 행 수 ≥ n_det 인 호출마다
    state["last"] = (layer_idx, F_det, A_lang, A_mask) 로 덮어쓴다(forward 끝에는 마지막 계층 값이 남는다).
    state["kv0"] 는 표본마다(호출자가 지움) 교사 토큰 0 의 K/V 를 한 번 계산해 둔다. 반환 = 원래 forward(복원용)."""
    import torch
    orig = mod.forward

    def _readout(q, kv, qwen_mask, qt, mav):
        kw = {}
        if mav is None:
            mav = qwen_mask is None or bool(qwen_mask.bool().all())
        if qwen_mask is not None and not mav:
            kw["key_padding_mask"] = qwen_mask.bool()
        if mod.route_type_ids is None:
            return mod._attn_only(q, kv, **kw)
        return mod._routed_attn(q, kv, qwen_mask, qt, row_offset=0)

    def wrapped(query, qwen_hidden, qwen_mask=None, layer_idx=0, qwen_type=None, kv=None, mask_all_valid=None, row_offset=0):
        out = orig(query, qwen_hidden, qwen_mask, layer_idx=layer_idx, qwen_type=qwen_type, kv=kv,
                   mask_all_valid=mask_all_valid, row_offset=row_offset)
        if int(row_offset) == 0 and query.shape[1] >= n_det:
            with torch.no_grad():
                if kv is None:
                    kv_l, qt = mod.project_kv(qwen_hidden, qwen_type, query.dtype)
                else:
                    kv_l, qt = kv, qwen_type
                if state.get("kv0") is None:
                    state["kv0"] = mod.project_kv(torch.zeros_like(qwen_hidden), qwen_type, query.dtype)[0]
                q = query[:, :n_det]
                a_l = _readout(q, kv_l, qwen_mask, qt, mask_all_valid)
                a_m = _readout(q, state["kv0"], qwen_mask, qt, mask_all_valid)
                state["last"] = (int(layer_idx), q.detach(), a_l.detach(), a_m.detach(), out[:, :n_det].detach())
        return out

    mod.forward = wrapped
    return orig


def det_gate(mod, layer_idx):
    """검출 구간(구간 0) 게이트 g (d,) — forward 와 같은 규칙(계층 범위 밖이면 마지막, gate_sep, 평가 배율)."""
    li = min(int(layer_idx), mod.gate.shape[0] - 1)
    g = mod.gate_sep[li][mod.sep_gate_segs.index(0)] if 0 in mod.sep_gate_segs else mod.gate[li][0]
    if not mod.training and mod.eval_gate_scale != 1.0:
        g = g * mod.eval_gate_scale
    return g


def parse():
    from mmcv import DictAction
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("checkpoint"); ap.add_argument("--out", required=True)
    ap.add_argument("--scene_stride", type=int, default=4)
    ap.add_argument("--max_samples", type=int, default=0, help=">0 이면 처음 N 표본 — 스모크 전용(smoke 표시, 관문 도구가 거부)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ref_dump", default=None, help="기존 select_splat_rescore dump.pt — 표본마다 cmd_rec·plan 비교")
    ap.add_argument("--n_check", type=int, default=50, help="처음 N 표본에서 (out − F) = g⊙A 판독 검사")
    ap.add_argument("--cfg-options", nargs="+", action=DictAction, default=None)
    return ap.parse_args()


def main():
    a = parse()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    # GPU 는 명시 승인 값과 같을 때만(실수로 CARLA·핵심 학습 GPU 에 올리지 않게): LCG_ALLOW_GPU=<같은 번호>
    if not (cvd and cvd.isdigit() and os.environ.get("LCG_ALLOW_GPU") == cvd):
        raise SystemExit("단일 GPU 지정 + LCG_ALLOW_GPU=<같은 번호> 필요(사용자 승인 GPU 만)")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요(기존 기록과 같은 결정적 규약)")
    import torch
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint, wrap_fp16_model
    from mmdet.apis import set_random_seed
    from mmdet.datasets import build_dataloader
    from torch.utils.data import Subset
    from tools.select_splat_rescore import _setup, train_dataset, subset_indices
    os.makedirs(a.out, exist_ok=True)
    outp = os.path.join(a.out, "dump.pt")
    if os.path.exists(outp):
        raise SystemExit(f"{outp} 이미 있음 — 덮어쓰지 않는다(다른 --out)")
    cfg = _setup(a.config, a.cfg_options)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    ds = train_dataset(cfg)
    infos = ds.data_infos
    idx = subset_indices(infos, a.scene_stride)
    if a.max_samples > 0:
        idx = idx[:a.max_samples]
    ref = None
    if a.ref_dump:
        rd = torch.load(a.ref_dump, map_location="cpu", weights_only=False)
        if os.path.realpath(rd["checkpoint"]) != os.path.realpath(a.checkpoint) or rd.get("scene_stride") != a.scene_stride:
            raise SystemExit(f"ref_dump 체크포인트/stride 불일치: {rd['checkpoint']} / {rd.get('scene_stride')}")
        ref = {s["idx"]: s for s in rd["samples"]}
        del rd
    set_random_seed(0, deterministic=False)   # select_splat_rescore dump 와 같음
    from mmdet.models import build_detector
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16", None) is not None:
        wrap_fp16_model(model)
    tl = torch.load
    torch.load = functools.partial(tl, weights_only=False)
    try:
        load_checkpoint(model, a.checkpoint, map_location="cpu")
    finally:
        torch.load = tl
    model = MMDataParallel(model, device_ids=[0]).eval()
    dec = model.module.head.onedecoder_head
    pd = dec.plan_decoder
    qmod = dec.qwen_token_attn
    if qmod is None:
        raise SystemExit("qwen_token_attn 이 없다 — 언어 융합 모델이 아니다")
    n_det = int(qmod.seg_bounds[0])
    state = {}
    install_readout_hook(qmod, n_det, state)
    gi = [tuple(t) for t in pd.anchor_types].index(("temp", "2hz"))
    rec = {}
    orig_select = pd.select

    def rec_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
        cmd = int(data["gt_ego_fut_cmd"].argmax(dim=-1)[0]) if cls_preds[gi].shape[1] > 1 else 0
        cls_all = det_output["classification"][-1].sigmoid()[0].float()
        conf = cls_all.max(dim=-1).values
        keep = conf >= SCORE_THRESH
        feat = det_output["instance_feature"][0]
        if feat.shape[0] != n_det or "last" not in state:
            raise RuntimeError(f"검출 행 {feat.shape[0]} != {n_det} 또는 qwen_attn 판독 없음")
        li, F_, A_l, A_m, O_ = state["last"]
        rec.clear()
        rec.update(cls=cls_preds[gi][0, cmd].detach().float().cpu(), reg=reg_preds[gi][0, cmd].detach().float().cpu(),
                   conf=conf[keep].cpu(), anchors=det_output["prediction"][-1][0][keep].detach().float().cpu(),
                   mcls=motion_output["classification"][-1].sigmoid()[0][keep].detach().float().cpu(),
                   mreg=motion_output["prediction"][-1].cumsum(-2)[0][keep][..., :pd.ego_fut_ts, :].detach().float().cpu())
        rec["feat"] = dict(f=feat[keep].detach().half().cpu(), r_lang=A_l[0][keep].half().cpu(), r_mask=A_m[0][keep].half().cpu(),
                           det_cls=cls_all[keep].half().cpu(), qwen_layer=li)
        if state.get("n_checked", 0) < a.n_check:   # (out − F) = g ⊙ A 검사(디코더가 실제로 쓴 판독인지)
            g = det_gate(qmod, li).to(A_l.dtype)
            err = float(((O_ - F_) - g * A_l).abs().max())
            scale = float((g * A_l).abs().max()) + 1e-6
            state.setdefault("check_err", []).append(err / scale)
            if err > 1e-3 * scale + 1e-4:
                raise RuntimeError(f"판독 검사 실패: |(out−F) − g⊙A| {err:.3g} (규모 {scale:.3g})")
            state["n_checked"] = state.get("n_checked", 0) + 1
        return orig_select(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
    pd.select = rec_select
    loader = build_dataloader(Subset(ds, idx), samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    samples = []
    ref_diff = dict(n=0, max_abs=0.0, plan_mismatch=0)
    t0 = time.time()
    for j, data in enumerate(loader):
        i = idx[j]
        info = infos[i]
        state.pop("kv0", None); state.pop("last", None)
        with torch.no_grad():
            r = model(return_loss=False, rescale=True, **data)[0]
        r = r.get("img_bbox", r)
        if not rec:
            raise RuntimeError(f"색인 {i}: select 가 불리지 않았다 — 기록 불가")
        m = np.asarray(info["gt_ego_fut_masks"], np.float32)
        feat = rec.pop("feat")
        s = dict(idx=i, token=info["token"], cmd_rec=dict(rec), feat=feat, plan=np.asarray(r["plan_temp_2hz"], np.float32),
                 rescore_mode=pd.rescore_mode, gt=np.asarray(info["gt_ego_fut_trajs"], np.float32).cumsum(0)[:6, :2], gt_mask=m,
                 fut=ds._get_fut_boxes(i, info) if (m == 1).all() else None)
        if ref is not None:
            q = ref.get(i)
            if q is None or q["token"] != s["token"]:
                raise RuntimeError(f"ref_dump 에 색인 {i} 없음/토큰 불일치")
            for k in ("cls", "reg", "conf", "anchors", "mcls", "mreg"):
                x, y = s["cmd_rec"][k], q["cmd_rec"][k]
                if x.shape != y.shape:
                    raise RuntimeError(f"색인 {i} {k} 모양 {tuple(x.shape)} != ref {tuple(y.shape)}")
                if x.numel():
                    ref_diff["max_abs"] = max(ref_diff["max_abs"], float((x - y).abs().max()))
            ref_diff["plan_mismatch"] += int(np.abs(s["plan"] - q["plan"]).max() > 1e-4)
            ref_diff["n"] += 1
        samples.append(s)
        rec.clear()
        if (j + 1) % 500 == 0:
            el = time.time() - t0
            print(f"[{j + 1}/{len(idx)}] {el:.0f}s ({el / (j + 1):.3f}s/표본) ref 최대차 {ref_diff['max_abs']:.3g} "
                  f"계획 불일치 {ref_diff['plan_mismatch']}", flush=True)
    meta = dict(config=a.config, checkpoint=os.path.realpath(a.checkpoint), scene_stride=a.scene_stride, smoke=bool(a.max_samples),
                n=len(samples), n_det=n_det, ref_dump=a.ref_dump, ref_diff=ref_diff,
                readout_check_rel_err_max=float(max(state.get("check_err", [0.0]))), n_readout_checked=state.get("n_checked", 0))
    torch.save(dict(samples=samples, **meta), outp + ".tmp")
    os.replace(outp + ".tmp", outp)
    print(f"[완료] {outp}: 표본 {len(samples)} ({time.time() - t0:.0f}s) {meta}")


if __name__ == "__main__":
    main()
