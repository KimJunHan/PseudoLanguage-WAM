# 수정(2026-11-19): 새 파일 — ROS2 추론 코어 동등성 시험용 가짜 교사 빌더. LAQ_TEACHER_BUILDER=cache_teacher_builder:build 로
#   폐쇄루프 에이전트(LaQTeacherSparseAgent)에 끼워, 온라인 교사 대신 학습 캐시(data/bench2drive/laq_cache)의 토큰을 돌려준다.
#   시험 스크립트가 `set_provider(fn)` 로 넘긴 함수 fn(sim_t) -> TeacherTokens 를 호출한다. 실제 평가에는 쓰지 않는다.
import torch

_PROVIDER = None
_DEVICE = "cuda"


def set_provider(fn):
    global _PROVIDER
    _PROVIDER = fn


class _CacheTeacher:
    def __init__(self, device):
        self.device = device
        self.n_calls = 0
        self.calls = []

    def __call__(self, sim_t, *, cams, cams_prev, prev_available, tick_data, ego, ego_line=None):
        if _PROVIDER is None:
            raise RuntimeError("cache_teacher_builder: set_provider() 가 호출되지 않았다")
        if len(cams) != 6 or len(cams_prev) != 6:
            raise ValueError("영상 6 장 기대")
        tt = _PROVIDER(float(sim_t))
        kw = tt.to_torch(self.device)
        self.n_calls += 1
        self.calls.append(dict(sim_t=float(sim_t), token=tt.meta.get("token"), ego_line=ego_line, command=int(getattr(tick_data["command"], "value", tick_data["command"]))))
        return dict(qwen_hidden=kw["qwen_hidden"], qwen_mask=kw["qwen_mask"], qwen_type=kw["qwen_type"], ego_line=ego_line)


_SINGLETON = {}


def build(device="cuda"):
    if "t" not in _SINGLETON:
        _SINGLETON["t"] = _CacheTeacher(device)
    return _SINGLETON["t"]
