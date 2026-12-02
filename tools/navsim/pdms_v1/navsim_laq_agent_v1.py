"""수정(2026-11-16): LaQ-AD NAVSIM — navsim **v1.1** devkit 의 PDMS(navtest) 채점용 "사전 계산 궤적" 에이전트.

왜 새 파일인가: v1.1 의 AbstractAgent.__init__ 은 trajectory_sampling 인자를 받지 않는다(requires_scene 만;
navsim_v1_1/navsim/agents/abstract_agent.py:13-18). v2 용 tools/navsim/navsim_laq_agent.py 는 그 인자를 넘기므로
v1.1 에서 그대로 쓸 수 없고, 기존 파일은 수정하지 않는다.

궤적 변환은 v2 경로(navsim_laq_agent.py)와 **같은 식**이다:
    Trajectory(np.asarray(preds[token], dtype=np.float32), TrajectorySampling(time_horizon=4, interval_length=0.5))
  - 입력: NavsimDataset.evaluate 가 쓴 navsim_pred.pkl ({장면 token: (8,3) float32 ego rear-axle 국소 (x, y, heading)})
  - v1.1 러너 run_pdm_score.py:83-87 은 requires_scene=True 면 compute_trajectory(agent_input, scene) 를 부른다.
    scene 에서 쓰는 것은 scene.scene_metadata.initial_token 하나뿐(미래 정답 프레임은 읽지 않는다).
  - token 누락·형식 오류는 예외 → 러너가 valid=False 로 남기고 check_pdms_v1_csv.py 가 전체를 실패 처리한다(no-skip).

안전장치: navsim 패키지가 기대한 v1.1 작업 트리(NAVSIM_V1_ROOT)에서 import 됐는지 initialize() 에서 확인한다.
  editable 설치(navsim_ref = v2)는 그대로 두고 PYTHONPATH 로만 v1.1 을 앞세우므로, ray 워커까지 v1.1 코드가 쓰였는지
  여기서 강제로 확인한다(아니면 예외 → 모든 장면 invalid → 점수 보고 안 함).
"""
import os
import pickle

import numpy as np
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

import navsim
from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import AgentInput, Scene, SensorConfig, Trajectory


class NavsimLaqAgentV1(AbstractAgent):
    def __init__(self, trajectory_sampling: TrajectorySampling, pred_path: str, expected_navsim_root: str):
        super().__init__(requires_scene=True)
        self._trajectory_sampling = trajectory_sampling
        self._pred_path = pred_path
        self._expected_navsim_root = expected_navsim_root
        self._preds = None

    def name(self) -> str:
        return "navsim_laq_agent_v1"

    def get_sensor_config(self) -> SensorConfig:
        return SensorConfig.build_no_sensors()

    def initialize(self) -> None:
        got = os.path.realpath(os.path.dirname(navsim.__file__))
        want = os.path.realpath(os.path.join(self._expected_navsim_root, "navsim"))
        if got != want:
            raise RuntimeError(f"navsim 패키지가 v1.1 작업 트리가 아니다: {got} (기대 {want})")
        with open(self._pred_path, "rb") as f:
            self._preds = pickle.load(f)
        n = self._trajectory_sampling.num_poses
        for tok, p in self._preds.items():
            p = np.asarray(p)
            if p.shape != (n, 3) or not np.isfinite(p).all():
                raise ValueError(f"{tok}: 궤적 형식 오류 {p.shape} (기대 {(n, 3)})")

    def compute_trajectory(self, agent_input: AgentInput, scene: Scene) -> Trajectory:
        tok = scene.scene_metadata.initial_token
        if tok not in self._preds:
            raise KeyError(f"사전 계산 궤적에 장면 {tok} 가 없다")
        return Trajectory(np.asarray(self._preds[tok], dtype=np.float32), self._trajectory_sampling)
