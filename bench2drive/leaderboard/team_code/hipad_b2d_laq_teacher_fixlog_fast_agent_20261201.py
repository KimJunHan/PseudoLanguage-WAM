# 수정(2026-12-01): 새 파일 — 220 단계용 하네스 속도 개선 에이전트(사용자 결정 12-01 "220 단계부터 적용", docs/b2d_throughput_diag_20261201.md C·D).
#   LaQTeacherFixLogAgent(hipad_b2d_laq_teacher_fixlog_agent_20261130.py, 수정 안 함)를 상속하고, 정책 입력이 아닌 부분만 바꾼다:
#   (1) 시각화 전용 BEV 카메라(512×512, 'bev')를 센서 목록에서 뺀다 → CARLA 가 틱마다 렌더링하는 뷰가 7 → 6(정책 카메라 6 대만).
#       기반 tick() 이 input_data['bev'] 를 무조건 읽으므로 같은 모양의 0 영상을 넣는다. tick_data['bev'] 는 visualize() 에서만 쓰인다
#       (hipad_b2d_agent.py:374·405·682 확인, 교사·학생·PID 는 안 씀).
#   (2) visualize() 는 영상(images/*.jpg: 6 캠 + BEV 합성, 2 틱마다 저장)을 만들지 않고 metas/<frame>.json(PID·계획 값)만 같은 간격으로 쓴다.
#   (3) metric_info.json: 기반 run_step 은 매 틱 지금까지의 전체 dict 를 indent=4 로 다시 쓴다(경로 끝 3.3 MB, 비용 ∝ 틱²).
#       → 매 틱 쓰기를 미루고 METRIC_FLUSH_EVERY 틱마다 + destroy() 에서 한 번 쓴다. 마지막 파일 내용은 같다(같은 dict, 같은 json.dump 인자).
#       구현: hipad_b2d_agent 모듈의 json 이름을 이 에이전트 인스턴스의 metric_info 를 알아보는 얇은 대리 객체로 바꾼다(그 외 dump·다른 객체는 원래 json 으로).
#   제어·모델 입력(6 캠 JPEG 압축·복원, GPS·IMU·속도, 교사 호출)은 바뀌지 않는다. 정책 카메라 6 대 영상이 같은지는 220 직전 스모크로 확인한다
#   (scripts/b2d/smoke_220fast_20261201.sh, tools/verify_b2d/smoke_cam_hash_220fast_20261201.py).
import json as _json

import numpy as np

import hipad_b2d_agent as _HB
from hipad_b2d_laq_teacher_fixlog_agent_20261130 import LaQTeacherFixLogAgent

METRIC_FLUSH_EVERY = 400   # 틱(20 s). 경로가 비정상 종료돼도 잃는 기록을 제한한다
_BEV_SHAPE = (512, 512, 4)  # 기반 sensors() 의 'bev' 카메라(width 512, height 512, BGRA)


def get_entry_point():
    return 'LaQTeacherFixLogFastAgent'


class _JsonProxy:
    """hipad_b2d_agent 모듈 안의 json 이름 대신. 등록된 metric_info dict 를 쓰는 dump 만 미루고 나머지는 원래 json 그대로."""
    def __init__(self):
        self._defer = {}   # id(dict) → agent

    def __getattr__(self, name):
        return getattr(_json, name)

    def dump(self, obj, fp, *args, **kwargs):
        ag = self._defer.get(id(obj))
        if ag is not None and ag.metric_info is obj and getattr(fp, "name", "").endswith("metric_info.json"):
            ag._metric_pending = (args, kwargs)
            if ag.step % METRIC_FLUSH_EVERY == 0:
                ag._metric_last_text = _json.dumps(obj, *args, **kwargs)   # json.dump 와 같은 문자열(같은 인코더·인자)
            fp.seek(0)
            fp.write(ag._metric_last_text)   # 'w' 로 막 열려 비워진 파일에 직전 저장본을 되돌려 둔다(중간 상태가 비지 않게)
            return None
        return _json.dump(obj, fp, *args, **kwargs)


_PROXY = _JsonProxy()
_HB.json = _PROXY


class LaQTeacherFixLogFastAgent(LaQTeacherFixLogAgent):
    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self._metric_last_text = ""
        self._metric_pending = None
        _PROXY._defer[id(self.metric_info)] = self

    def sensors(self):
        return [s for s in super().sensors() if s.get('id') != 'bev']

    def tick(self, input_data):
        if 'bev' not in input_data:
            input_data = dict(input_data)
            input_data['bev'] = (None, np.zeros(_BEV_SHAPE, np.uint8))
        return super().tick(input_data)

    def visualize(self, tick_data, inputs, outputs, pred_temp_traj, target_point):
        with open(self.save_path / 'metas' / ('%04d.json' % self.step), 'w') as f:
            _json.dump(self.pid_metadata, f, indent=4)

    def _flush_metric(self):
        if getattr(self, "_metric_pending", None) is not None:
            args, kwargs = self._metric_pending
            with open(self.save_path / 'metric_info.json', 'w') as f:
                _json.dump(self.metric_info, f, *args, **kwargs)

    def destroy(self):
        try:
            self._flush_metric()
        finally:
            _PROXY._defer.pop(id(getattr(self, "metric_info", None)), None)
            super().destroy()
