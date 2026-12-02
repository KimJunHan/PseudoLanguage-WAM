# 신규(2026-12-02): 사용자 결정(12-02) 후보 재채점 splat 통일 — B2D 폐쇄 루프 에이전트 사본(준비만, CARLA 기동은 사용자 승인 뒤).
#   LaQTeacherSparseAgent(hipad_b2d_laq_teacher_agent.py, 수정 안 함)와 제어·모델 입력이 같다. 차이는 config 뿐:
#   configs/splat_unify/b2d_test_e3_nuim_splat.py (계획 디코더 = SparsePlanDecoderSplatUnified: temp_2hz 48 후보 splat 점유 → 모드 번호 하나를
#   모든 묶음에 적용, 정지 게이트 box 유지). 디코더 종류가 다르면 시작 때 멈춘다(조용히 원 디코더로 달리지 않음).
#   틱마다 save_path/splat_select.jsonl 에 (step, 고른 모드, 원 규칙(refer argmax) 모드, 고른 모드의 P, 최대 P) 를 남긴다(값 무관 진단).
#   실행 예(승인 뒤): run_eval 스크립트에 TEAM_AGENT=<이 파일>, TEAM_CONFIG="<config>+<ckpt>+<save_name>" (기존 LaQ 교사 에이전트와 같은 형식).
import json

from hipad_b2d_laq_teacher_agent import LaQTeacherSparseAgent


def get_entry_point():
    return 'LaQTeacherSplatAgent'


class LaQTeacherSplatAgent(LaQTeacherSparseAgent):
    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        m = getattr(self.model, "_model", self.model)
        self._pdec = m.head.onedecoder_head.plan_decoder
        if type(self._pdec).__name__ != "SparsePlanDecoderSplatUnified":
            raise RuntimeError(f"계획 디코더 {type(self._pdec).__name__} — configs/splat_unify/b2d_test_e3_nuim_splat.py 로 실행할 것")
        self._sel_f = open(self.save_path / "splat_select.jsonl", "a")

    def run_step(self, input_data, timestamp):
        control = super().run_step(input_data, timestamp)
        s = getattr(self._pdec, "_sel_last", None)
        if s is not None:
            mode = int(s["mode"][0]); P = s["P"]
            rec = dict(step=self.step, mode=mode, refer_argmax=int(s["refer_argmax"][0]),
                       P_sel=None if P is None else float(P[0, mode]), P_max=None if P is None else float(P[0].max()))
            self._sel_f.write(json.dumps(rec) + "\n")
            if self.step % 100 == 0:
                self._sel_f.flush()
        return control

    def destroy(self):
        try:
            self._sel_f.close()
        except Exception as e:   # 닫기 실패는 기록만(평가 결과와 무관) — 원인을 숨기지 않도록 출력
            print(f"[splat agent] 로그 닫기 실패: {e}")
        super().destroy()
