# 폐루프 학생 에이전트 단계별 시간 측정 + 학습 없는 부가 작업 경량화(LaQTeacherSparseAgent / hipad_b2d_agent.SparseAgent 를 고치지 않고 인스턴스에 덧씌움).
#   단계: jpeg(기반 tick: JPEG 20 왕복·경로 계획) / teacher(교사 스케줄러 step = 0.5 s 마다 교사 서버 호출) / pipe(전처리) /
#         model(학생 순전파, cuda 동기화) / json(metric_info.json 매 틱 전체 다시 쓰기) / vis(2 틱마다 시각화 그림·json 저장)
#   WAM_LITE_IO=1 이면 계산 결과에 영향 없는 부가 작업만 줄인다: 시각화 끔, metric_info.json 은 경로 끝(destroy)에 한 번만 쓴다.
import json as _json
import os
import sys
import time

import torch

STAGES = ("jpeg", "teacher", "pipe", "model", "json", "vis")


class _TimedJson:
    """기반 모듈의 json 이름을 바꿔 끼워 dump 시간만 잰다(나머지는 원래 json)."""

    def __init__(self, rec, lazy):
        self._rec, self._lazy, self._last = rec, lazy, None

    def dump(self, obj, fp, *a, **k):
        t = time.perf_counter()
        if self._lazy and getattr(fp, "name", "").endswith("metric_info.json"):
            self._last = (fp.name, a, k)                        # 경로 끝에 한 번 쓴다(내용은 같은 dict)
        else:
            _json.dump(obj, fp, *a, **k)
        self._rec["json"] += 1000 * (time.perf_counter() - t)

    def __getattr__(self, n):
        return getattr(_json, n)


class _TimedModel:
    def __init__(self, m, rec):
        self.__dict__["_m"], self.__dict__["_rec"] = m, rec

    def __call__(self, *a, **k):
        torch.cuda.synchronize(); t = time.perf_counter()
        out = self._m(*a, **k)
        torch.cuda.synchronize(); self._rec["model"] += 1000 * (time.perf_counter() - t)
        return out

    def __getattr__(self, n):
        return getattr(self._m, n)

    def __setattr__(self, n, v):
        setattr(self._m, n, v)


def _wrap(rec, key, fn):
    def g(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            rec[key] += 1000 * (time.perf_counter() - t)
    return g


def install(agent):
    """agent.setup() 뒤에 부른다. 반환 rec(dict) 는 틱마다 new_tick() 으로 비우고 row() 로 읽는다."""
    lite = os.environ.get("WAM_LITE_IO", "0") == "1"
    rec = dict.fromkeys(STAGES, 0.0)
    base_mod = next((sys.modules[c.__module__] for c in type(agent).__mro__ if c.__name__ == "SparseAgent"), None)   # json·visualize 사용처
    tj = _TimedJson(rec, lite)
    if base_mod is not None:
        base_mod.json = tj
    agent.teacher_sched.step = _wrap(rec, "teacher", agent.teacher_sched.step)
    agent.model = _TimedModel(agent.model, rec)
    if lite:
        agent.is_visualize = False
    agent.visualize = _wrap(rec, "vis", agent.visualize)
    orig_tick = agent.tick                                       # jpeg = LaQ tick 전체 - 교사 step

    def tick(*a, **k):
        t = time.perf_counter(); t0 = rec["teacher"]
        try:
            return orig_tick(*a, **k)
        finally:
            rec["jpeg"] += 1000 * (time.perf_counter() - t) - (rec["teacher"] - t0)
    agent.tick = tick

    def _pipe_wrap():
        p = agent.inference_only_pipeline
        if not getattr(p, "_timed", False):
            w = _wrap(rec, "pipe", p)
            w._timed = True
            agent.inference_only_pipeline = w
    _pipe_wrap()

    def new_tick():
        for k in STAGES:
            rec[k] = 0.0

    def row():
        return tuple(rec[k] for k in STAGES)

    def flush():
        if tj._last is not None and hasattr(agent, "metric_info"):
            name, a, k = tj._last
            with open(name, "w") as f:
                _json.dump(agent.metric_info, f, *a, **k)
    rec_api = dict(rec=rec, new_tick=new_tick, row=row, flush=flush, lite=lite)
    print(f"[stage-timer] 단계 측정 설치, 부가 작업 경량화 WAM_LITE_IO={int(lite)}", flush=True)
    return rec_api
