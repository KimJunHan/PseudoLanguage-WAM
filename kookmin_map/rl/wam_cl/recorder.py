# 폐쇄루프 학생 입력·출력 기록(오프라인 경량화 비교용). wam_cascade_agent.setup 이 WAM_RECORD=<폴더> 일 때 stage_timer 뒤에 부른다.
#   틱마다(모델 호출마다) 학생 모델이 받은 kwargs 전체(img 텐서·img_metas·projection_mat·…·qwen_hidden/mask/type·ego_input)와
#   에이전트가 쓰는 계획 출력(plan_speed_5hz, plan_spat_2m)을 <폴더>/tick_<k>.pt 로 저장한다. 교사 출력은 바뀔 때만 따로 저장(qwen_<j>.pt).
#   WAM_RECORD_FROM(기본 0) 번째 호출부터 WAM_RECORD_N(기본 200) 개.
import os

import torch


def _cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu().clone()
    if isinstance(x, dict):
        return {k: _cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_cpu(v) for v in x)
    return x


class _Rec:
    def __init__(self, m, out, start, n):
        self.__dict__.update(_m=m, _out=out, _start=start, _n=n, _k=0, _q=-1, _qkey=None)

    def __call__(self, *a, **kw):
        o = self._m(*a, **kw)
        k = self._k
        self.__dict__["_k"] = k + 1
        if self._start <= k < self._start + self._n:
            qh = kw.get("qwen_hidden")
            key = (qh.data_ptr(), tuple(qh.shape), float(qh.float().sum())) if qh is not None else None
            if key != self._qkey:
                self.__dict__["_q"] = self._q + 1
                self.__dict__["_qkey"] = key
                torch.save({n: _cpu(kw[n]) for n in ("qwen_hidden", "qwen_mask", "qwen_type", "ego_input") if n in kw},
                           os.path.join(self._out, f"qwen_{self._q:04d}.pt"))
            rest = {n: _cpu(v) for n, v in kw.items() if n not in ("qwen_hidden", "qwen_mask", "qwen_type")}
            bb = o[0]["img_bbox"]
            outs = {n: _cpu(bb[n]) for n in ("plan_speed_5hz", "plan_spat_2m", "plan_temp_2hz") if n in bb}
            torch.save(dict(k=k, kwargs=rest, args=_cpu(a), q=self._q, out=outs), os.path.join(self._out, f"tick_{k:05d}.pt"))
        return o

    def __getattr__(self, n):
        return getattr(self._m, n)

    def __setattr__(self, n, v):
        setattr(self._m, n, v)


def install(agent):
    out = os.environ["WAM_RECORD"]
    os.makedirs(out, exist_ok=True)
    start = int(os.environ.get("WAM_RECORD_FROM", "0"))
    n = int(os.environ.get("WAM_RECORD_N", "200"))
    inj = agent.model.__dict__.get("_m", agent.model)   # stage_timer._TimedModel → _TeacherInjectingModel(._model = 실제 학생)
    assert type(inj).__name__ == "_TeacherInjectingModel", type(inj)
    inj._model = _Rec(inj._model, out, start, n)
    print(f"[recorder] {out} 호출 {start}..{start + n - 1} 기록", flush=True)
