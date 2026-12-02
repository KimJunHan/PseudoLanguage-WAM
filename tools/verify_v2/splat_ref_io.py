# 수정(2026-11-10): 사용자 결정 "선택적 Gaussian splatting(가·나·다) 구현" — 끔(기본값) 비트 동일 검사용 고정 입력·출력 생성기(새 파일).
#   tools/verify_v2/test_selective_splat_cpu.py 가 쓴다. --save 로 "수정 전 소스" 출력을 저장하고, 시험은 같은 입력을 수정 후 소스에
#   넣어 저장값과 비트 단위(torch.equal)로 비교한다. 입력은 모두 고정 시드로 만든다(CPU, GPU 없음).
#   대상: (1) MapAlignedPlanTruncatedDiffusion — 2단계 config 값(score_thr 0.4, 선택적, 경계 자르기, gauss t)으로 학습·평가 출력
#         (2) SparsePlanDecoder.decode — rescore(상자 충돌, 0/1 억제) 포함 계획 후처리 출력
#         (3) SparseOneDecoder.loss_plan — 인지 고정 2단계 config 로 만든 디코더의 계획 손실(층 6 개)
#   사용(저장소 루트): OPENBLAS_CORETYPE=SkylakeX PYTHONPATH=. CUDA_VISIBLE_DEVICES="" python tools/verify_v2/splat_ref_io.py --save <파일.pt>
import argparse
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

_orig_load = torch.load
def _load(*a, **kw):
    kw.setdefault("weights_only", False)
    return _orig_load(*a, **kw)
torch.load = _load

import projects.mmdet3d_plugin  # noqa: F401
import tools.plan_diffusion_map_register  # noqa: F401

DIFF_KW = dict(embed_dims=256, ego_fut_ts=6, num_train_timesteps=1000, trunc_steps=50, infer_t=8, beta_start=1e-4,
               beta_end=0.02, norm_scale=(13.0, 29.0), norm_offset=(-1.0, 27.0), infer_seed=0,
               score_thr=0.4, lane_class_ids=(1, 2), boundary_class_ids=(2,), search_radius=3.5,
               boundary_margin=0.1, clip_to_boundary=True, t_sampling="gauss", t_std=8.0, selective=True)
STAGE2_CFG = "configs/nuscenes/v2_teacher/stage2/train_e3_nuim_frozen_percep.py"


def make_map(B=2, M=12, P=20, seed=0):
    """차선·경계 다발(전방 곧은 선·기운 선·꺾인 선) + 점수. pts (B,M,P,2) m, scores (B,M,3) 확률."""
    g = torch.Generator().manual_seed(seed)
    pts = torch.zeros(B, M, P, 2)
    for b in range(B):
        for m in range(M):
            x0 = float(torch.empty(1).uniform_(-12, 12, generator=g))
            ang = float(torch.empty(1).uniform_(-0.6, 0.6, generator=g))
            bend = float(torch.empty(1).uniform_(-0.02, 0.02, generator=g))
            s = torch.linspace(-5, 55, P)
            pts[b, m, :, 0] = x0 + s * np.sin(ang) + bend * s ** 2
            pts[b, m, :, 1] = s * np.cos(ang)
    scores = torch.rand(B, M, 3, generator=g)
    scores[:, :2] = scores[:, :2] * 0.5 + 0.5      # 일부 확실한 요소
    return {"pts": pts, "scores": scores}


def make_anchor(B=2, N=48, T=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    v = torch.empty(B, N, 1, 1).uniform_(0, 4, generator=g)
    lat = torch.empty(B, N, 1, 1).uniform_(-0.5, 0.5, generator=g)
    t = torch.arange(1, T + 1).view(1, 1, T, 1).float()
    xy = torch.cat([lat * t ** 1.5, v * t], -1)
    return xy.reshape(B, N, T * 2)


def run_diffusion():
    from projects.mmdet3d_plugin.models.decoder.noise_t.plan_diffusion_map import MapAlignedPlanTruncatedDiffusion
    torch.manual_seed(123)
    m = MapAlignedPlanTruncatedDiffusion(**DIFF_KW)
    mp, an = make_map(), make_anchor()
    out = {}
    m.train()
    torch.manual_seed(7)
    out["diff_train_x"], out["diff_train_temb"] = m(an.clone(), map_memory=mp)
    torch.manual_seed(7)
    out["diff_train_nomap_x"], _ = m(an.clone(), map_memory=None)
    m.eval()
    with torch.no_grad():
        out["diff_eval_x"], out["diff_eval_temb"] = m(an.clone(), map_memory=mp)
    return {k: v.detach().clone() for k, v in out.items()}


def make_det_motion(B=2, A=40, seed=3):
    g = torch.Generator().manual_seed(seed)
    anc = torch.zeros(B, A, 11)
    anc[..., 0] = torch.empty(B, A).uniform_(-10, 10, generator=g)
    anc[..., 1] = torch.empty(B, A).uniform_(-5, 30, generator=g)
    anc[..., 3] = torch.log(torch.empty(B, A).uniform_(3.5, 5.0, generator=g))
    anc[..., 4] = torch.log(torch.empty(B, A).uniform_(1.6, 2.1, generator=g))
    anc[..., 5] = torch.log(torch.full((B, A), 1.6))
    yaw = torch.empty(B, A).uniform_(-3.14, 3.14, generator=g)
    anc[..., 6], anc[..., 7] = yaw.sin(), yaw.cos()
    det_cls = torch.randn(B, A, 10, generator=g) * 2 - 1
    mot_cls = torch.randn(B, A, 6, generator=g)
    mot_reg = torch.randn(B, A, 6, 12, 2, generator=g) * 0.6
    det_output = {"classification": [det_cls], "prediction": [anc]}
    motion_output = {"classification": [mot_cls], "prediction": [mot_reg]}
    return det_output, motion_output


def make_plan_output(B=2, L=6, N=48, T=6, seed=5, requires_grad=False):
    g = torch.Generator().manual_seed(seed)
    preds, clss = [], []
    for _ in range(L):
        an = make_anchor(B, N, T, seed=seed + 11).reshape(B, N, T, 2)
        d = torch.diff(torch.cat([torch.zeros(B, N, 1, 2), an], 2), dim=2)
        d = d + torch.randn(B, N, T, 2, generator=g) * 0.3
        p = d.reshape(B, N, T * 2).clone().requires_grad_(requires_grad)
        c = (torch.randn(B, N, 1, generator=g) * 2).requires_grad_(requires_grad)
        preds.append(p); clss.append(c)
    return {"prediction": preds, "classification": clss}


def make_data(B=2, T=6, seed=9):
    g = torch.Generator().manual_seed(seed)
    gt = torch.zeros(B, T, 2)
    gt[..., 1] = torch.empty(B, 1).uniform_(1, 4, generator=g)
    gt[..., 0] = torch.randn(B, T, generator=g) * 0.1
    mask = torch.ones(B, T); mask[1, -1] = 0
    cmd = torch.zeros(B, 3); cmd[0, 2] = 1; cmd[1, 0] = 1
    data = {"gt_ego_fut_trajs_2hz": gt, "gt_ego_fut_masks_2hz": mask, "gt_ego_fut_cmd": cmd,
            "gt_bboxes_3d": [], "gt_agent_fut_trajs": [], "gt_agent_fut_masks": [], "gt_map_pts": [], "gt_map_labels": []}
    for b in range(B):
        na = 5 + 3 * b
        bx = torch.zeros(na, 9)
        bx[:, 0] = torch.empty(na).uniform_(-6, 6, generator=g); bx[:, 1] = torch.empty(na).uniform_(0, 20, generator=g)
        bx[:, 3] = 4.4; bx[:, 4] = 1.9; bx[:, 5] = 1.6; bx[:, 6] = torch.empty(na).uniform_(-3, 3, generator=g)
        data["gt_bboxes_3d"].append(bx)
        data["gt_agent_fut_trajs"].append(torch.randn(na, 12, 2, generator=g) * 0.8)
        fm = torch.ones(na, 12); fm[0, 3:] = 0
        data["gt_agent_fut_masks"].append(fm)
        mp = make_map(1, 6, 20, seed=20 + b)["pts"][0]                       # (6, 20, 2)
        data["gt_map_pts"].append(mp[:, None].repeat(1, 38, 1, 1))         # VectorizeMap(permute) 모양 (M, 38, 20, 2)
        data["gt_map_labels"].append(torch.tensor([0, 1, 1, 2, 2, 1])[:6])
    return data


def build_head():
    from mmcv import Config
    from mmdet.models import build_detector
    cfg = Config.fromfile(STAGE2_CFG)
    if cfg.get("custom_imports", None):
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**cfg["custom_imports"])
    cfg.model.pretrained = None
    torch.manual_seed(0)
    det = build_detector(cfg.model)
    return det.head.onedecoder_head, cfg


def run_decode(dec=None):
    if dec is None:
        dec, _ = build_head()
    pdec = dec.plan_decoder
    det_output, motion_output = make_det_motion()
    plan_output = make_plan_output()
    data = {"gt_ego_fut_cmd": make_data()["gt_ego_fut_cmd"]}
    with torch.no_grad():
        res = pdec.decode(None, det_output, motion_output, plan_output, data)
    out = {}
    for i, r in enumerate(res):
        for k, v in r.items():
            out[f"decode_{i}_{k}"] = v.detach().clone()
    return out


def make_collide_inputs():
    """계획 모드 일부의 경로 위에 확신도 높은 정지 물체를 둔 입력(종전 상자 rescore 가 실제로 일부 모드를 억제하는 경우)."""
    det_output, motion_output = make_det_motion()
    plan_output = make_plan_output()
    data = {"gt_ego_fut_cmd": make_data()["gt_ego_fut_cmd"]}
    cmd = data["gt_ego_fut_cmd"].argmax(-1)
    reg = plan_output["prediction"][-1].reshape(2, 3, 16, 6, 2).cumsum(-2)
    anc = det_output["prediction"][-1]
    det_output["classification"][-1][:, 4:] = -6.0          # 나머지 물체는 문턱(0.15) 미달 → 경로 위 4 개만 유효
    for b in range(2):
        for j, mode in enumerate((0, 3, 7, 11)):
            anc[b, j, :2] = reg[b, cmd[b], mode, 3]
            anc[b, j, 3] = np.log(4.5); anc[b, j, 4] = np.log(1.9)
            det_output["classification"][-1][b, j] = 4.0
            motion_output["prediction"][-1][b, j] = 0.0
    return det_output, motion_output, plan_output, data


def run_decode_collide(dec=None):
    if dec is None:
        dec, _ = build_head()
    det_output, motion_output, plan_output, data = make_collide_inputs()
    with torch.no_grad():
        res = dec.plan_decoder.decode(None, det_output, motion_output, plan_output, data)
    out = {}
    for i, r in enumerate(res):
        for k, v in r.items():
            out[f"decodecol_{i}_{k}"] = v.detach().clone()
    return out


def run_loss(dec=None):
    if dec is None:
        dec, _ = build_head()
    plan_output = make_plan_output(requires_grad=True)
    data = make_data()
    losses = dec.loss_plan(None, None, None, plan_output, data)
    tot = sum(v for v in losses.values())
    tot.backward()
    out = {f"loss_{k}": v.detach().clone() for k, v in losses.items()}
    out["loss_grad_pred0"] = plan_output["prediction"][-1].grad.detach().clone()
    out["loss_grad_cls0"] = plan_output["classification"][-1].grad.detach().clone()
    return out


def run_all():
    out = run_diffusion()
    dec, _ = build_head()
    out.update(run_decode(dec))
    out.update(run_decode_collide(dec))
    out.update(run_loss(dec))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", required=True)
    a = ap.parse_args()
    out = run_all()
    torch.save(out, a.save)
    print(f"저장 {a.save}: {len(out)} 텐서")
    for k, v in out.items():
        print(f"  {k}: {tuple(v.shape)} {v.dtype} sum={float(v.double().sum()):.6f}")
