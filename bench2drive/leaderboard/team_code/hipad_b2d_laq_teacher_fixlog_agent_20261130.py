# 수정(2026-11-30): 새 파일 — LaQTeacherSparseAgent(hipad_b2d_laq_teacher_agent.py, 수정 안 함) + 계획 디코더 수정 진단 기록.
#   제어·모델 입력은 원 에이전트와 같다. 디코더가 SparsePlanDecoderRescoreFix 면 틱마다 fix_last(all_col 원판정·다수결 판정·
#   t=0 겹침 물체 수·겹침 물체를 빼면 all_col 이 풀리는지)를 save_path/rescore_fix.jsonl 에 한 줄씩 남긴다(docs/b2d_agent_fix_20261130.md).
#   원 디코더(SparsePlanDecoder)면 아무것도 쓰지 않는다 → 기준(수정 없음) 실행에도 같은 에이전트를 쓸 수 있다.
import json

from hipad_b2d_laq_teacher_agent import LaQTeacherSparseAgent


def get_entry_point():
    return 'LaQTeacherFixLogAgent'


class LaQTeacherFixLogAgent(LaQTeacherSparseAgent):
    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        m = getattr(self.model, "_model", self.model)
        self._pdec = m.head.onedecoder_head.plan_decoder
        self._fix_on = type(self._pdec).__name__ == "SparsePlanDecoderRescoreFix"
        self._fix_f = open(self.save_path / "rescore_fix.jsonl", "a") if self._fix_on else None

    def run_step(self, input_data, timestamp):
        control = super().run_step(input_data, timestamp)
        if self._fix_on:
            self._fix_f.write(json.dumps(dict(step=self.step, **self._pdec.fix_last)) + "\n")
            if self.step % 100 == 0:
                self._fix_f.flush()
        return control

    def destroy(self):
        if self._fix_f is not None:
            self._fix_f.close()
        super().destroy()
