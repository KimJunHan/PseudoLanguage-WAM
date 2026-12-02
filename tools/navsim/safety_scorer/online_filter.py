# 수정(2026-11-17): 안전 판정 필터의 온라인(모델 안 GPU) 구현 — 신규 파일. 모델 소스 무수정(forward hook + 인스턴스 속성 감싸기만).
"""apply_split.py(오프라인, 덤프한 numpy 위에서 CPU)와 **같은 규칙**을 추론 중 GPU 에서 바로 적용한다.
  특징   = plan_refine.{0..5}.plan_cls_branch 의 **마지막 호출 입력**(dump_eval_split.py 와 같은 포착, 실제로는 늘 plan_refine.5) → 명령 묶음 16 모드.
           오프라인 덤프는 이 특징을 fp16 으로 저장했으므로 같은 값을 쓰려고 fp16 반올림 후 fp32 로 되돌린다(match_offline_fp16).
  궤적   = 명령 묶음의 16 모드 누적 궤적(라이다 프레임, 8×2) → (x − (32, −1)) / (34, 24) → 16-d.
  거부   = rescore 출력 ≤ −998(−999 감점).  장면 안 상대 특징 4 개 = common.extra_features 와 같은 식.
  헤드   = common.SafetyHeads(fp32, GPU) → 보정 온도로 나눈 뒤 시그모이드(float64) → risk = 1 − Π(1 − p) (NC·DAC·TTC).
  규칙 A = 선택 모드(rescore 최대) 의 risk ≥ τ 이면, 거부 아님 ∧ risk ≤ risk(선택) − δ 인 모드 중 rescore 최대로 바꾼다(없으면 그대로).
연결:
  eager  : plan_decoder.rescore(입력 = 원시 logit 포착) 와 plan_decoder.select(결과 선택 교체)를 인스턴스 속성으로 감싼다.
           select 원본은 그대로 돌고(argmax 포함), 끝에 _vis_modes(명령 묶음 전 모드·rescore 후 점수)에서 필터가 고른 모드로 바꾼다.
  graph  : FastStudent(tools/latency/student_fast.py)의 _rescore·_plan_part 를 같은 방식으로 감싼다 — 모두 고정 모양 GPU 연산이라
           CUDA Graph 캡처 안에 들어간다(호스트 동기화·H2D 없음: 상수는 생성 때 GPU 에 미리 둔다).
제한: num_group 1, anchor ("temp","2hz"), rescore box, adapt_status False(NAVSIM 최종 config) — 아니면 생성 때 멈춘다.
plan_modes·plan_mode_probs(시각화 출력)는 바꾸지 않는다. 바뀌는 것은 선택 궤적(plan_temp_2hz)뿐."""
import json
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

SENT = -999.0


class OnlineSafetyFilter:
    def __init__(self, det, heads_path, rule_json, match_offline_fp16=True):
        self.det = det
        od = det.head.onedecoder_head
        self.pdec = pdec = od.plan_decoder
        if not (pdec.num_group == 1 and list(pdec.anchor_types) == [("temp", "2hz")] and pdec.with_rescore
                and pdec.rescore_mode == "box" and not pdec.adapt_status):
            raise RuntimeError("가정 위반(num_group 1·temp 2hz·rescore box·adapt_status False)")
        dev = next(det.parameters()).device
        ck = torch.load(heads_path, map_location="cpu", weights_only=True)
        if list(ck["heads"]) != list(C.HEADS):
            raise RuntimeError(f"헤드 순서 {ck['heads']} ≠ {C.HEADS}")
        self.heads = C.SafetyHeads(n_extra=int(ck.get("n_extra", 0)))
        self.heads.load_state_dict(ck["state_dict"])
        self.heads = self.heads.to(dev).float().eval()
        for p_ in self.heads.parameters():
            p_.requires_grad_(False)
        rj = json.load(open(rule_json))
        if rj["rule"] != "A":
            raise RuntimeError("온라인 구현은 규칙 A 만")
        self.tau, self.delta = float(rj["params"]["tau"]), float(rj["params"]["delta"])
        self.T = torch.tensor([ck["temperatures"][h] for h in C.HEADS], dtype=torch.float64, device=dev)
        self.off = torch.tensor(C.NORM_OFFSET, device=dev)
        self.scale = torch.tensor(C.NORM_SCALE, device=dev)
        self.match_offline_fp16 = match_offline_fp16
        self.enabled = True
        self.cap = {}
        self.last = {}
        self.hook_names = []
        for n, mod in det.named_modules():
            if n.startswith("head.onedecoder_head.plan_refine.") and n.endswith(".plan_cls_branch"):
                self.hook_names.append(n)
                mod.register_forward_hook(self._hook(n))
        if not self.hook_names:
            raise RuntimeError("plan_cls_branch 없음")

    def _hook(self, name):
        def hk(m, inp, outp):
            self.cap["feat"] = inp[0]          # 참조만(복사·동기화 없음) — graph 캡처 때는 graph 메모리 텐서
            self.cap["layer"] = name
        return hk

    # ------------------------------------------------------------------ 규칙 본체(고정 모양, GPU)
    def core(self, q, raw, resc, reg):
        """q (B,16,256), raw·resc (B,16), reg (B,16,T,2) 누적 궤적 → (new (B,), sel (B,), risk (B,16) float64)."""
        B = raw.shape[0]
        q = q.float()
        if self.match_offline_fp16:
            q = q.half().float()
        reg = reg.float()
        traj = ((reg - self.off) / self.scale).reshape(B, 16, -1)
        resc64 = resc.double()
        veto = resc64 <= SENT + 1.0
        raw64 = raw.double()
        L = torch.linalg.vector_norm(reg[:, :, -1].double(), dim=-1)
        rk = torch.argsort(torch.argsort(raw64, dim=1, stable=True), dim=1, stable=True).double() / 15.0
        extra = torch.stack([raw64 - raw64.amax(1, keepdim=True), rk, L / 40.0,
                             L / torch.clamp(L.amax(1, keepdim=True), min=1e-3)], -1).float()
        z = self.heads(q, traj, veto.float(), extra if self.heads.n_extra else None)
        p = 1.0 / (1.0 + torch.exp(-z.double() / self.T))
        r = 1.0 - torch.prod(1.0 - p, -1)
        sel = resc64.argmax(1)
        rt = r.gather(1, sel[:, None])
        C_ = ~veto & (r <= rt - self.delta)
        alt = torch.where(C_, resc64, torch.full_like(resc64, float("-inf"))).argmax(1)
        new = torch.where((rt[:, 0] >= self.tau) & C_.any(1), alt, sel)
        return new, sel, r

    def _feat_cmd(self, cmd, B):
        f = self.cap["feat"]
        f = f.reshape(B, 3, 16, f.shape[-1])
        return f[torch.arange(B, device=f.device), cmd]

    # ------------------------------------------------------------------ eager 연결
    def install_eager(self):
        pdec = self.pdec
        rescore0, select0 = pdec.rescore, pdec.select
        flt = self

        def rescore(plan_cls, *args, **kw):
            flt.cap["raw"] = plan_cls
            return rescore0(plan_cls, *args, **kw)

        def select(ego_output, det_output, motion_output, cls_preds, reg_preds, data):
            flt.cap.pop("raw", None)
            cls_o, reg_o = select0(ego_output, det_output, motion_output, cls_preds, reg_preds, data)
            if not flt.enabled or "raw" not in flt.cap:   # rescore 미호출(det·motion 빈 출력)이면 원래 선택 그대로
                return cls_o, reg_o
            reg_full, cls_full = pdec._vis_modes
            B = reg_full.shape[0]
            cmd = data["gt_ego_fut_cmd"].argmax(dim=-1)
            new, sel, r = flt.core(flt._feat_cmd(cmd, B), flt.cap["raw"], cls_full, reg_full)
            bi = torch.arange(B, device=new.device)
            flt.last = dict(new=new, sel=sel, risk=r, layer=flt.cap["layer"])
            return [cls_full[bi, new]], [reg_full[bi, new]]
        pdec.rescore, pdec.select = rescore, select
        self._eager_orig = (rescore0, select0)

    # ------------------------------------------------------------------ CUDA Graph(FastStudent) 연결
    def install_fast(self, fs):
        rescore0, part0 = fs._rescore, fs._plan_part
        flt = self

        def _rescore(pdec, plan_cls, *args, **kw):
            flt.cap["raw"] = plan_cls
            return rescore0(pdec, plan_cls, *args, **kw)

        def _plan_part(ego_output, det_output, motion_output, planning_output, data):
            out = part0(ego_output, det_output, motion_output, planning_output, data)
            if not flt.enabled:
                return out
            reg_full, cls_full = out["plan_modes"][None], flt._resc_full
            B = 1
            cmd = data["gt_ego_fut_cmd"].argmax(dim=-1)
            new, sel, r = flt.core(flt._feat_cmd(cmd, B), flt.cap["raw"], cls_full, reg_full)
            flt.last = dict(new=new, sel=sel, risk=r, layer=flt.cap["layer"])
            out["plan_temp_2hz"] = reg_full[0].index_select(0, new)[0]
            return out

        def _rescore_keep(pdec, plan_cls, *args, **kw):
            res = _rescore(pdec, plan_cls, *args, **kw)
            flt._resc_full = res[0]
            return res
        fs._rescore, fs._plan_part = _rescore_keep, _plan_part
