# B2D 온라인 교사 고속 서버 — laq_teacher_server_b2d_20261126.py 와 같은 프로토콜(laq-b2d-teacher-server/1)·같은 클라이언트
#   (laq_teacher_client_b2d_20261118.py, LAQ_TEACHER_BUILDER=laq_teacher_client_b2d_20261118:build)로 바꿔 끼운다.
#   그대로 쓰는 것: 모델·문법·템플릿 적재와 검사(OnlineTeacherB2D), 요청 전처리(prepare), 행 후처리(_row: 문맥 길이·텍스트 구간·layout 검사,
#     7 폴더 자르기, bf16), 연결·배치 대기·종료 처리(TeacherServer).
#   바뀐 것: infer_batch 의 계산만 fast_engine.FastTeacherEngine 으로 — 행마다 배치 1:
#     시각 특징 재사용(직전 6 장 = 직전 호출 현재 6 장, 내용 해시) + 시각 인코더 CUDA 그래프 + prefill 1 회
#     + 문법 강제 토큰 묶음 그래프 디코드(+ 선택 torch.compile) + 디코드 중 layer-18 은닉 수집(2 차 순전파 없음).
#   차이: 원 서버는 배치 16 복제(캐시와 같은 커널)인데 여기는 배치 1 → bf16 동률 뒤집힘으로 정답 토큰 약 3~4 % 가 다를 수 있다
#     (HF 배치 1↔2 차이와 같은 수준, results_g/noise_floor_b2.json). hello 응답에 engine='fast' 를 넣어 로그로 구분한다.
#   실행 예(sv 컨테이너, CARLA 와 다른 GPU):
#     CUDA_VISIBLE_DEVICES=1 setsid nohup .venvs/teacher/bin/python rl/teacher_lite/laq_teacher_server_fast.py --fold A \
#       --model laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa --socket /tmp/laq_teacher_A.sock --cache_root none [--compile] \
#       > logs/teacher_server_fast.log 2>&1 &
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM = os.environ.get("LAQ_TEAM_CODE", "/workspace/sv/third_party/PseudoLanguage-WAM/bench2drive/leaderboard/team_code")
for p in (TEAM, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
import laq_teacher_builder_b2d as TB  # noqa: E402
import laq_teacher_server_b2d_20261126 as SV  # noqa: E402


class FastBatchedTeacherB2D(SV.BatchedTeacherB2D):
    """적재·검사·후처리는 BatchedTeacherB2D 그대로, 계산만 고속 엔진."""

    def __init__(self, *args, compile=False, vis_cache=48, max_rows=16, **kwargs):
        super().__init__(*args, gen_batch=max_rows, fwd_batch=1, **kwargs)
        torch = self.torch
        if self.dt != torch.bfloat16 or self.attn != "sdpa":
            raise RuntimeError(f"고속 엔진은 bf16·sdpa 전용 (지금 {self.dtype_name}·{self.attn})")
        torch.set_float32_matmul_precision("highest")      # 디코드 fp32 어텐션 행렬곱에 TF32 금지
        from fast_engine import FastTeacherEngine
        self.engine = FastTeacherEngine(self.model, self.proc, self.grammar, layer=self.layer, compile=compile, vis_cache=vis_cache,
                                        tok_lock=self.tok_lock, log=lambda s: print(s, flush=True))

    def infer_batch(self, rows, pad_mode="none", return_folders=False):
        """rows = [(12 영상 prev_first, user 텍스트)] → 행별 결과(원 서버와 같은 키) + 배치 정보. 행은 차례로 배치 1 계산."""
        torch, E, S = self.torch, self.E, self.S
        n = len(rows)
        if not 1 <= n <= self.gen_batch:
            raise ValueError(f"행 수 {n} (1..{self.gen_batch})")
        res, tv, tg, P = [], 0.0, 0.0, None
        for im, text in rows:
            if len(im) != E.N_IMG:
                raise ValueError(f"영상 수 {len(im)} != {E.N_IMG}")
            with self.tok_lock:
                prompt = self.proc.apply_chat_template(S.build_messages(self.sys0, text, E.N_IMG), tokenize=False,
                                                       add_generation_prompt=True)
            if not prompt.endswith("<|im_start|>assistant\n"):
                raise RuntimeError("프롬프트가 생성 프롬프트로 끝나지 않는다")
            r = self.engine.run(im, prompt)
            if len(r["gen"]) != E.LY.ANSWER_TOKENS:
                raise RuntimeError(f"생성 길이 {len(r['gen'])} != {E.LY.ANSWER_TOKENS}")
            P = r["P"]
            tv += r["vis_s"]
            tg += r["prefill_s"] + r["decode_s"]
            gen = torch.tensor(r["gen"], device=r["ids"].device)
            with self.tok_lock:
                res.append(self._row(r["H"], r["ids"], gen, P, text, return_folders))
        st = self.engine.stats
        binfo = dict(n=n, G=n, F=1, P=int(P), prep_s=round(tv, 3), gen_s=round(tg, 3), fwd_s=0.0, pad_diff=0,
                     vis_hit=int(st["vis_hit"]), vis_miss=int(st["vis_miss"]))
        return res, binfo

    def warmup(self):
        """회색 영상 2 회(시각 그래프 캡처·할당자 예열). 결과는 버린다."""
        from PIL import Image
        torch = self.torch
        text, _ = TB.user_text(4, (0.0, 10.0), (0.0, 0.0, 0.0))
        im = [Image.new("RGB", (1600, 900), (128, 128, 128)) for _ in range(2 * TB.N_CAMS)]
        t0 = time.time()
        self.infer_batch([(im, text)] * 2)
        torch.cuda.synchronize()
        return dict(sec=round(time.time() - t0, 1), peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["A", "B"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--cache_root", default=os.path.join(TB._REPO, "data", "bench2drive", "laq_cache"),
                    help="7 폴더 _meta 대조용 캐시 루트. 로컬처럼 캐시가 없으면 none(클라이언트도 LAQ_TEACHER_CACHE_ROOT=none)")
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--compile", action="store_true", help="디코드 그래프 torch.compile(캡처 약 11 분, 디코드 약 25 % 단축)")
    ap.add_argument("--vis_cache", type=int, default=48, help="시각 특징 캐시 영상 수(클라이언트 4 개 × 12 장)")
    ap.add_argument("--max_batch", type=int, default=16, help="한 번에 모을 최대 요청 수(계산은 행마다 차례로)")
    ap.add_argument("--max_wait", type=float, default=0.05, help="첫 요청 뒤 다른 요청을 기다리는 시간(행마다 계산이라 짧게)")
    ap.add_argument("--active_window", type=float, default=300.0)
    ap.add_argument("--log", default=None)
    ap.add_argument("--no_warmup", action="store_true")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    T = FastBatchedTeacherB2D(a.model, a.fold, device="cuda", layer=a.layer, dtype="bf16", attn="sdpa", cache_root=a.cache_root,
                              compile=a.compile, vis_cache=a.vis_cache, max_rows=a.max_batch)
    if not a.no_warmup:
        print(f"[teacher-server-fast] warmup {json.dumps(T.warmup())}", flush=True)
    srv = SV.TeacherServer(T, a.socket, SV.authkey_from_env(), max_wait=a.max_wait, max_batch=a.max_batch, pad_mode="none",
                           log_path=a.log, active_window=a.active_window)
    srv.info.update(engine="fast", compile=bool(a.compile), vis_reuse=True, server_file=os.path.basename(__file__))
    srv.serve()


if __name__ == "__main__":
    main()
