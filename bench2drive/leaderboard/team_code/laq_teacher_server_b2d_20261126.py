# 수정(2026-11-26): 새 파일 — laq_teacher_server_b2d_20261118.py(sha256 a420cdfc…ec6a02)의 사본 + 스레드 경합 수정 2 건.
#   원본은 fold A 220 경로 실행이 쓰던 파일이라 편집하지 않는다(실행 중 스크립트 편집 금지). 바뀐 곳은 모두 '# 수정(2026-11-26)' 표시.
#   (1) 근본 원인(fold A 11-26 03:32 중단, s10 "RuntimeError: Already borrowed"): 같은 HF fast tokenizer(Rust 객체, PyO3 빌림 검사)를
#       연결 스레드(_handle → prepare 의 self.tok(text))와 GPU 작업 스레드(infer_batch 의 self.proc(..., padding=True) → enable_padding,
#       _row 의 tok.decode·analyse_answer 의 tok(text) → no_padding)가 잠금 없이 동시에 썼다. transformers
#       set_truncation_and_padding 이 호출마다 백엔드 padding 상태를 바꾸므로(가변 빌림) 다른 스레드의 인코딩(공유 빌림)과 겹치면
#       tokenizers 가 "Already borrowed" 를 낸다. → 토크나이저·프로세서를 쓰는 모든 곳을 한 잠금(self.tok_lock)으로 감싼다.
#       pad_token_id 도 property(백엔드 token_to_id 호출)라 생성 때 읽지 않도록 __init__ 에서 한 번 읽어 둔다(self.PAD).
#       생성·순전파(GPU)는 토크나이저를 안 쓰므로 잠금 밖 — 계산 순서·입력이 원본과 같아 결과는 비트 동일(시험으로 확인).
#   (2) 잠재 경합: _worker 가 배치 기록 때 self._n_active()(self.last_req 순회)와 len(self.conns)를 잠금 없이 읽었다. 연결 스레드가
#       같은 순간 last_req 를 바꾸면 "dictionary changed size during iteration" → 배치 전체가 '배치 실패' 로 회신(→ 실행 중단).
#       → self.cond 안에서 한 번에 읽는다. n_batches·n_rows 갱신도 cond 안에서(stats 응답과 일관).
# 수정(2026-11-18): 새 파일 — B2D 폐쇄루프 온라인 교사 "서버"(fold 하나당 프로세스 하나, 에이전트와 같은 GPU).
#   목적: 지금 에이전트는 교사 1 회 호출마다 같은 표본 1 개를 16 번 복제한 배치(캐시 생성 batch 16 과 같은 커널을 고르게 하려는 것)를
#   돌려 55~64 s 를 쓴다. 이 서버는 동시에 도는 여러 경로 실행(에이전트 프로세스)의 서로 다른 요청을 최대 16 행까지 한 배치로 묶어
#   한 번의 생성으로 처리한다. 계산은 캐시 생성기(tools/vla_teacher/extract_teacher_cache_b2d.py run())의 배치 루프 본문 그대로:
#     proc(text=16 행, images=16×12 장, padding=True, 왼쪽 패딩) → generate(do_sample=False, min=max=547, 문법 제약 make_logits_processor(P, 16))
#     → 생성 열 전체를 fwd_batch(4) 행씩 lm_forward(mrope) 로 다시 순전파, layer-18 hook → 행별 7 폴더 자르기.
#   요청이 16 개보다 적으면 행 0 의 복제로 16 행을 채운다(pad_mode="replica", 기본). 배치 크기가 bf16 커널 선택을 바꾸므로
#   (배치 1 은 캐시와 토큰 0/8 일치, results/b2d_prep/teacher_builder_gpu_foldA_b1.log) 배치 크기를 캐시와 같은 16 으로 고정한다.
#   프롬프트 길이(=영상 크기 + user 텍스트 토큰 수)가 다른 요청은 같은 배치에 넣지 않는다(왼쪽 패딩이 생기면 캐시와 비트 동일을
#   보장할 수 없음). B2D 프롬프트는 설계상 길이가 고정이라 실제로는 항상 한 묶음이다. 배치 안에 패딩이 생기면 즉시 예외.
#   교사 본체·검사(캐시 _meta 대조·layout·context 길이·텍스트 구간)는 laq_teacher_builder_b2d.OnlineTeacherB2D 를 그대로 상속해 쓴다.
#
#   통신: multiprocessing.connection(AF_UNIX 소켓, authkey). 클라이언트 = laq_teacher_client_b2d_20261118.py (에이전트 빌더 계약 build()).
#     hello  → 서버 설정(fold·모델 폴더·체크포인트 해시·gen/fwd 배치) 회신. 클라이언트가 자기 LAQ_TEACHER_FOLD/MODEL 과 대조.
#     infer  → 12 영상(uint8 RGB 배열, prev_first) + 명령·목표점·자차 값·자차 줄 → 행 결과(qwen_hidden (L,D) bf16 CPU 텐서 등) 또는 오류.
#   배치 시작 규칙: (a) 대기 요청 수 ≥ min(16, 활성 클라이언트 수 = --active_window 초 안에 요청한 연결) 이거나
#     (b) max(첫 대기 요청 도착, GPU 가 비게 된 시각) 뒤 --max_wait 초가 지남(_take_batch 설명 참조).
#   종료: SIGTERM/SIGINT → 대기 요청에 오류 회신, 연결 닫기, 소켓 파일 삭제, 즉시 종료(배치 계산 중이어도). setsid 로 띄워 PGID 로 끈다.
#   CUDA 오류(배치 계산 중 'CUDA' 포함 예외)면 그 배치 요청에 오류를 회신하고 서버를 끝낸다(클라이언트는 EOF → 오류, 멈추지 않음).
#
#   실행 예(같은 GPU, fold 마다 하나):
#     source /home1/irteam/data-vol1/hipad_env.sh
#     OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<gpu> setsid nohup python \
#       bench2drive/leaderboard/team_code/laq_teacher_server_b2d_20261126.py --fold A \
#       --model results/vla_teacher/b2d/b2d_merged_foldA_qa --socket /tmp/laq_teacher_A.sock > server_A.log 2>&1 &
import argparse
import json
import os
import signal
import sys
import threading
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import laq_teacher_builder_b2d as TB  # noqa: E402

PROTO = "laq-b2d-teacher-server/1"
DEFAULT_AUTHKEY = b"laq-b2d-teacher-20261118"


def authkey_from_env():
    return os.environ.get("LAQ_TEACHER_SERVER_AUTHKEY", DEFAULT_AUTHKEY.decode()).encode()


class BatchedTeacherB2D(TB.OnlineTeacherB2D):
    """OnlineTeacherB2D 의 적재·검사를 그대로 쓰고, 서로 다른 행 여러 개를 캐시 생성기와 같은 방식으로 한 배치에 처리한다."""

    def __init__(self, *args, **kwargs):
        # 수정(2026-11-26): 토크나이저·프로세서 공용 잠금(연결 스레드 여럿 + GPU 작업 스레드). 적재(단일 스레드) 뒤 pad id 를 고정해 둔다.
        super().__init__(*args, **kwargs)
        self.tok_lock = threading.Lock()
        self.PAD = self.tok.pad_token_id
        if self.PAD is None:
            raise RuntimeError("토크나이저 pad_token_id 가 없다")

    def prepare(self, req):
        """요청 → (12 PIL 영상, user 텍스트, 자차 줄, 묶음 키). OnlineTeacherB2D.__call__ 의 infer 앞부분과 같은 계산."""
        from PIL import Image
        cmd = TB.command_value(int(req["command"]))
        tp = np.asarray(req["target_point"], np.float32)
        text, line = TB.user_text(cmd, tp, tuple(req["ego"]), req.get("ego_line"))
        arrs = req["imgs"]
        if len(arrs) != 2 * TB.N_CAMS:
            raise ValueError(f"영상 수 {len(arrs)} != {2 * TB.N_CAMS}")
        imgs = []
        for a in arrs:
            a = np.asarray(a)
            if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
                raise ValueError(f"영상 배열 형식 {a.dtype} {a.shape} (uint8 H×W×3 RGB 기대)")
            imgs.append(Image.fromarray(a, "RGB"))
        with self.tok_lock:   # 수정(2026-11-26): 연결 스레드에서 토크나이저 사용 — 작업 스레드와 같은 잠금
            n_user = len(self.tok(text, add_special_tokens=False)["input_ids"])
        key = (tuple(im.size for im in imgs), n_user)   # 같은 키 = 같은 프롬프트 토큰 길이(영상 토큰 수는 크기로 정해짐)
        return imgs, text, line, key, cmd, tp

    def infer_batch(self, rows, pad_mode="replica", return_folders=False):
        """rows = [(12 영상 prev_first, user 텍스트)], 1 ≤ n ≤ gen_batch. 반환: 행별 dict(infer() 와 같은 키) 목록 + 배치 정보.
        pad_mode: "replica" = 행 0 복제로 gen_batch 행을 채움(기본, 캐시와 같은 배치 크기) | "none" = n 행 그대로(비교 시험용)."""
        torch, E, S = self.torch, self.E, self.S
        G, F = self.gen_batch, self.fwd_batch
        n = len(rows)
        if not 1 <= n <= G:
            raise ValueError(f"행 수 {n} (1..{G})")
        if pad_mode == "replica":
            run = list(rows) + [rows[0]] * (G - n)
        elif pad_mode == "none":
            run = list(rows)
        else:
            raise ValueError(pad_mode)
        Gr = len(run)
        t0 = time.time()
        texts, imgs = [], []
        with self.tok_lock:   # 수정(2026-11-26): 채팅 템플릿·프로세서(토크나이저 padding 상태 변경 + 인코딩)를 잠금 안에서
            for im, text in run:
                prompt = self.proc.apply_chat_template(S.build_messages(self.sys0, text, E.N_IMG), tokenize=False,
                                                       add_generation_prompt=True)
                if not prompt.endswith("<|im_start|>assistant\n"):
                    raise RuntimeError("프롬프트가 생성 프롬프트로 끝나지 않는다")
                if len(im) != E.N_IMG:
                    raise ValueError(f"영상 수 {len(im)} != {E.N_IMG}")
                texts.append(prompt)
                imgs.extend(im)
            enc = self.proc(text=texts, images=imgs, return_tensors="pt", padding=True)
        if not bool((enc["attention_mask"] == 1).all()):
            raise RuntimeError("배치 안에 왼쪽 패딩이 생겼다(프롬프트 길이가 다른 행) — 서버 묶음 키 오류")
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        enc["pixel_values"] = enc["pixel_values"].to(self.dt)
        P = enc["input_ids"].shape[1]
        t_prep = time.time() - t0
        ans_n = E.LY.ANSWER_TOKENS
        gen_kw = dict(do_sample=False, min_new_tokens=ans_n, max_new_tokens=ans_n,
                      eos_token_id=[self.IMEND, self.EOT], pad_token_id=self.PAD, use_cache=True)   # 수정(2026-11-26): 미리 읽은 pad id(property → 백엔드 호출 회피)
        from transformers import LogitsProcessorList
        with torch.no_grad():
            out = self.model.generate(**enc, **gen_kw, logits_processor=LogitsProcessorList(
                [E.X.AG.make_logits_processor(self.grammar, P, Gr)]))
        gen = out[:, P:]
        if gen.shape[1] != ans_n:
            raise RuntimeError(f"생성 길이 {gen.shape[1]} != {ans_n}")
        t_gen = time.time() - t0 - t_prep
        n_pad_diff = int(sum(int(not torch.equal(gen[i], gen[0])) for i in range(n, Gr)))   # 복제 채움 행 ≠ 행 0 인 수(0 이어야 정상)
        if n_pad_diff:   # 수정(2026-11-18, 검토): 기록만 하지 않고 즉시 실패 — 같은 입력이 같은 배치 안에서 다르게 생성됐다는 뜻(행 독립 가정 붕괴)
            raise RuntimeError(f"채움 행 {n_pad_diff} 개가 행 0 과 다른 토큰을 생성했다(같은 입력·같은 배치) — 배치 행 독립 가정 위반, 결과 신뢰 불가")
        full = torch.cat([enc["input_ids"], gen], 1)
        am = torch.cat([enc["attention_mask"], torch.ones_like(gen)], 1)
        g = enc["image_grid_thw"]
        per = [int(a * b * c) for a, b, c in g.tolist()]
        Hrows = {}
        for b0 in range(0, n, F):    # 실제 행이 있는 묶음만(캐시 생성기와 같은 F 행 묶음; 마지막 묶음은 채움 행 포함 F 행)
            sl = slice(b0, b0 + F)
            i0, i1 = E.N_IMG * b0, E.N_IMG * min(b0 + F, Gr)
            batch = dict(input_ids=full[sl], attention_mask=am[sl], pixel_values=enc["pixel_values"][sum(per[:i0]):sum(per[:i1])],
                         image_grid_thw=g[i0:i1])
            cap = {}
            hk = self.model.model.layers[self.layer - 1].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0]))
            try:
                with torch.no_grad():
                    S.lm_forward(self.model, batch, "mrope")
            finally:
                hk.remove()
            for j in range(cap["h"].shape[0]):
                if b0 + j < n:
                    Hrows[b0 + j] = cap["h"][j]
        t_fwd = time.time() - t0 - t_prep - t_gen
        with self.tok_lock:   # 수정(2026-11-26): _row 의 tok.decode·analyse_answer(tok 인코딩·오프셋)를 잠금 안에서
            res = [self._row(Hrows[i], full[i], gen[i], P, rows[i][1], return_folders) for i in range(n)]
        binfo = dict(n=n, G=Gr, F=F, P=int(P), prep_s=round(t_prep, 3), gen_s=round(t_gen, 3), fwd_s=round(t_fwd, 3),
                     pad_diff=n_pad_diff)
        return res, binfo

    def warmup(self):
        """수정(2026-11-18, 검토): 소켓을 열기 전 16 행 배치 1 회(회색 영상·대표 프롬프트) — 최대 GPU 메모리를 미리 예약해
        실행 스크립트의 여유 메모리 확인이 서버 몫(≈ 38 GB)을 포함하게 한다. 결과는 버린다(이후 요청 결과는 바뀌지 않음:
        tools/verify_b2d/test_teacher_server_vs_replica_b2d_20261118.py 가 warmup 뒤 비트 동일을 확인)."""
        from PIL import Image
        torch = self.torch
        text, _ = TB.user_text(4, (0.0, 10.0), (0.0, 0.0, 0.0))
        im = [Image.new("RGB", (1600, 900), (128, 128, 128)) for _ in range(2 * TB.N_CAMS)]
        t0 = time.time()
        self.infer_batch([(im, text)] * self.gen_batch, pad_mode="replica")
        torch.cuda.synchronize()
        return dict(sec=round(time.time() - t0, 1), peak_reserved_gib=round(torch.cuda.max_memory_reserved() / 2**30, 2))

    def _row(self, H, full_i, gen_i, P, text, return_folders):
        """infer() 의 행 0 후처리를 행 i 에 대해 그대로(검사·자르기·bf16·폴더 순서 이어 붙이기)."""
        torch, E = self.torch, self.E
        ctx_pos, (ua, ub) = E.LY.context_positions(full_i[:P].tolist(), self.IMG, self.VEND, self.IMEND, E.CUR_BLOCK)
        if len(ctx_pos) != self.L_ctx:
            raise RuntimeError(f"context {len(ctx_pos)} != {self.L_ctx} (프롬프트 길이 비고정)")
        if self.tok.decode(full_i[ua:ub].tolist()) != text:
            raise RuntimeError("context 텍스트 구간이 user 텍스트와 다르다")
        info = E.analyse_answer(self.tok, gen_i.tolist(), self.template, self.grammar)
        if not info["layout_ok"]:
            raise RuntimeError(f"layout_bad (grammar_ok={info['grammar_ok']} pos={info['grammar_bad_pos']}, "
                               f"parse={info['parse_error']}) — 문법 제약 생성인데 위치가 어긋났다")
        hs = {"context": H[ctx_pos]}
        for k in E.LY.ANSWER_FOLDERS:
            hs[k] = H[[P + q for q in self.template[k]]]
        hs = {k: v.to(torch.bfloat16).contiguous() for k, v in hs.items()}
        hcat, mcat, tcat = [], [], []
        for tid, k in enumerate(TB.TEACHER_CACHE_FOLDERS):
            if tuple(hs[k].shape) != (self.Ls[k], self.D):
                raise RuntimeError(f"{k}: {tuple(hs[k].shape)} != ({self.Ls[k]}, {self.D})")
            if not bool(torch.isfinite(hs[k]).all()):
                raise RuntimeError(f"{k}: 은닉에 NaN/Inf")
            hcat.append(hs[k])
            mcat.append(torch.ones(self.Ls[k], dtype=torch.uint8, device=hs[k].device))
            tcat.append(torch.full((self.Ls[k],), tid, dtype=torch.long, device=hs[k].device))
        gl = gen_i.tolist()
        r = dict(qwen_hidden=torch.cat(hcat, 0)[None], qwen_mask=torch.cat(mcat, 0)[None], qwen_type=torch.cat(tcat, 0)[None],
                 teacher_info=dict(gen_ids=gl, gen_sha=TB._sha(json.dumps(gl))[:16], layout_ok=info["layout_ok"],
                                   parse_ok=info["parse_ok"], gen_text=info["gen_text"]))
        if return_folders:
            r["folders"] = {k: v.detach().to("cpu") for k, v in hs.items()}
        return r


# ---------------------------------------------------------------------------------------------- 서버
class _Req:
    __slots__ = ("cid", "rid", "key", "imgs", "text", "line", "meta", "t_in", "done", "result", "cancelled")

    def __init__(self, cid, rid, key, imgs, text, line, meta):
        self.cid, self.rid, self.key, self.imgs, self.text, self.line, self.meta = cid, rid, key, imgs, text, line, meta
        self.t_in = time.time()
        self.done = threading.Event()
        self.result = None
        self.cancelled = False


class TeacherServer:
    def __init__(self, teacher, sock_path, authkey, max_wait=30.0, max_batch=None, pad_mode="replica", log_path=None,
                 fail_after=None, active_window=300.0):
        self.T = teacher
        self.sock_path = sock_path
        self.authkey = authkey
        self.max_wait = float(max_wait)
        # 활성 클라이언트 = 최근 active_window 초 안에 연결했거나 요청한 연결(경로 사이 오래 쉬는 연결은 기다리지 않음)
        self.active_window = float(active_window)
        self.last_req = {}
        self.max_batch = int(max_batch or teacher.gen_batch)
        if not 1 <= self.max_batch <= teacher.gen_batch:
            raise ValueError(f"max_batch {self.max_batch} (1..{teacher.gen_batch})")
        self.pad_mode = pad_mode
        self.log_path = log_path
        self.fail_after = fail_after          # 시험 전용: 이 수의 배치를 끝낸 뒤 다음 배치 도중 프로세스 강제 종료(서버 죽음 시험)
        self.cond = threading.Condition()
        self.queue = []
        self.conns = {}
        self.stopping = False
        self.n_batches = 0
        self.n_rows = 0
        self.t_start = time.time()
        self.t_free = self.t_start             # GPU 작업 스레드가 마지막으로 비게 된 시각(대기 창의 기준)
        self.info = dict(proto=PROTO, fold=teacher.fold, model_dir=os.path.realpath(teacher.model_dir), layer=teacher.layer,
                         dtype=teacher.dtype_name, attn=teacher.attn, gen_batch=teacher.gen_batch, fwd_batch=teacher.fwd_batch,
                         pad_mode=pad_mode, max_batch=self.max_batch, max_wait=self.max_wait, active_window=self.active_window,
                         pid=os.getpid(), server_file=os.path.basename(__file__),   # 수정(2026-11-26): 어느 서버 판인지 로그로 확인
                         cache_check=None if teacher.cache_check is None else dict(
                             checkpoint_sha=teacher.cache_check["checkpoint_sha"], generation=teacher.cache_check["generation"]),
                         Ls=teacher.Ls, D=teacher.D)

    def _log(self, rec):
        if self.log_path:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------------- 연결 처리(연결마다 스레드)
    def _handle(self, conn, cid):
        rid = 0
        try:
            while not self.stopping:
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    break
                op = msg.get("op") if isinstance(msg, dict) else None
                if op == "hello":
                    conn.send(dict(ok=True, info=self.info))
                    continue
                if op == "stats":
                    with self.cond:   # 수정(2026-11-26, 검토): 값만 잠금 안에서 복사하고 send 는 밖에서(느린 클라이언트가 cond 를 붙잡지 않게)
                        st = dict(ok=True, n_batches=self.n_batches, n_rows=self.n_rows, queue=len(self.queue),
                                  clients=len(self.conns), uptime_s=round(time.time() - self.t_start, 1))
                    conn.send(st)
                    continue
                if op != "infer":
                    conn.send(dict(ok=False, error=f"모르는 op {op!r}"))
                    continue
                rid += 1
                try:
                    imgs, text, line, key, cmd, tp = self.T.prepare(msg)
                except Exception as e:   # 입력 오류(자차 줄 불일치 등) → 그 요청만 오류(교사 빌더와 같은 예외 문구)
                    conn.send(dict(ok=False, error=f"{type(e).__name__}: {e}"))
                    continue
                meta = dict(sim_t=float(msg.get("sim_t", 0.0)), command=cmd, target_point=[float(v) for v in tp],
                            ego=[float(v) for v in msg["ego"]], prev_available=bool(msg.get("prev_available", True)),
                            user_sha=TB._sha(text)[:16], route=msg.get("route"))
                r = _Req(cid, rid, key, imgs, text, line, meta)
                with self.cond:
                    if self.stopping:
                        conn.send(dict(ok=False, error="서버 종료 중"))
                        break
                    self.queue.append(r)
                    self.last_req[cid] = r.t_in
                    self.cond.notify_all()
                r.done.wait()
                try:
                    conn.send(r.result)
                except (OSError, EOFError):
                    break
        finally:
            with self.cond:
                self.conns.pop(cid, None)
                self.last_req.pop(cid, None)
                for q in self.queue:
                    if q.cid == cid:
                        q.cancelled = True
                self.queue = [q for q in self.queue if q.cid != cid]
                self.cond.notify_all()
            try:
                conn.close()
            except Exception:
                pass

    def _accept_loop(self, listener):
        cid = 0
        while not self.stopping:
            try:
                conn = listener.accept()
            except Exception as e:   # authkey 불일치·종료 중 닫힘
                if self.stopping:
                    break
                print(f"[teacher-server] accept 실패: {type(e).__name__}: {e}", flush=True)
                continue
            cid += 1
            with self.cond:
                self.conns[cid] = conn
                self.last_req[cid] = time.time()   # 연결 직후도 활성으로 센다(첫 요청 전 setup 중인 에이전트를 첫 배치에서 기다림)
                self.cond.notify_all()
            threading.Thread(target=self._handle, args=(conn, cid), daemon=True).start()

    # ---------------- 배치 작업(GPU, 스레드 하나)
    def _n_active(self, now):
        return sum(1 for t in self.last_req.values() if now - t <= self.active_window)

    def _take_batch(self):
        """배치 시작 규칙(수정 11-18 재시험 뒤): 대기 요청 수 ≥ min(16, 활성 클라이언트 수) 이거나, 대기 창이 지났을 때.
        대기 창 기준 = max(첫 대기 요청 도착, GPU 가 비게 된 시각) + max_wait. 처음 규칙(첫 요청 도착 + max_wait)은 배치 계산 중에
        도착한 요청이 계산이 끝나자마자 '오래 기다림' 으로 혼자 출발해, 박자가 어긋난 에이전트들이 영영 번갈아 1 행씩 도는 문제가
        있었다(에이전트 2 개 재생 시험: 8 배치 모두 1 행). 지금 규칙은 GPU 가 빈 뒤 최대 max_wait 동안 나머지 활성 클라이언트를 기다려
        다음 주기부터 한 배치로 맞물린다."""
        with self.cond:
            while True:
                if self.stopping:
                    return None
                if self.queue:
                    now = time.time()
                    need = min(self.max_batch, max(self._n_active(now), 1))
                    age = now - max(self.queue[0].t_in, self.t_free)
                    if len(self.queue) >= need or age >= self.max_wait:
                        key = self.queue[0].key
                        take = [q for q in self.queue if q.key == key][:self.max_batch]
                        ids = {id(q) for q in take}
                        self.queue = [q for q in self.queue if id(q) not in ids]
                        return take
                    self.cond.wait(timeout=max(0.05, self.max_wait - age))
                else:
                    self.cond.wait(timeout=1.0)

    def _worker(self):
        # 수정(2026-11-26, 검토): 작업 스레드가 try 밖 예외로 죽으면 프로세스는 살아 있는데 요청은 영원히 대기(클라이언트 540 s 시한까지,
        #   실행기의 서버 생존 감시도 못 봄)였다. → 예상 밖 예외면 원인을 찍고 대기 요청에 오류 회신·소켓 정리 뒤 프로세스를 끝낸다(rc 2,
        #   실행기는 서버 그룹 소멸로 즉시 중단 — 건너뛰지 않음).
        try:
            self._worker_loop()
        except BaseException as e:   # noqa: B902
            import traceback
            traceback.print_exc()
            print(f"[teacher-server] 작업 스레드 예상 밖 종료: {type(e).__name__}: {e} → 서버 종료", flush=True)
            self.shutdown(f"교사 서버 작업 스레드 오류: {type(e).__name__}: {e}")
            os._exit(2)

    def _worker_loop(self):
        while not self.stopping:
            take = self._take_batch()
            if not take:
                continue
            if self.fail_after is not None and self.n_batches >= self.fail_after:
                print("[teacher-server] 시험: --test_fail_after 도달 → 배치 도중 강제 종료(os._exit 3)", flush=True)
                threading.Timer(2.0, lambda: os._exit(3)).start()
            t_start = time.time()
            fatal = None
            try:
                res, binfo = self.T.infer_batch([(q.imgs, q.text) for q in take], pad_mode=self.pad_mode)
                dt = time.time() - t_start
                for q, r in zip(take, res):
                    r = dict(r)
                    # torch 텐서를 그대로 보내면 torch 가 multiprocessing 피클러에 등록한 공유 메모리 경로(resource_sharer,
                    #   프로세스 authkey 사용)로 넘어가 다른 프로세스 트리의 클라이언트에서 AuthenticationError 가 난다(11-18 실측).
                    #   → 값 자체를 numpy 배열로 보낸다(bf16 은 같은 비트의 int16 으로 보고 클라이언트가 bf16 으로 되돌림, 무손실).
                    out = dict(ok=True, qwen_hidden_bf16_as_i16=r["qwen_hidden"][0].to("cpu").contiguous().view(self.T.torch.int16).numpy(),
                               qwen_mask=r["qwen_mask"][0].to("cpu").numpy(), qwen_type=r["qwen_type"][0].to("cpu").numpy(),
                               ego_line=q.line,
                               teacher_info=dict(r["teacher_info"], replica_gen_diff=binfo["pad_diff"]),
                               server=dict(batch_id=self.n_batches, batch_n=binfo["n"], queue_s=round(t_start - q.t_in, 3),
                                           batch_s=round(dt, 3), **{k: binfo[k] for k in ("prep_s", "gen_s", "fwd_s", "P")}))
                    q.result = out
                    self._log(dict(kind="row", **q.meta, batch_id=self.n_batches, gen_sha=r["teacher_info"]["gen_sha"],
                                   layout_ok=r["teacher_info"]["layout_ok"], queue_s=out["server"]["queue_s"]))
                with self.cond:   # 수정(2026-11-26): last_req·conns 는 연결 스레드가 바꾸므로 잠금 안에서 읽는다(순회 중 크기 변경 예외 방지)
                    n_clients, n_act = len(self.conns), self._n_active(time.time())
                self._log(dict(kind="batch", batch_id=self.n_batches, t=round(t_start - self.t_start, 2), sec=round(dt, 3),
                               clients=n_clients, active=n_act, **binfo))
                print(f"[teacher-server] batch {self.n_batches}: {binfo['n']} 행 {dt:.1f}s (prep {binfo['prep_s']} gen "
                      f"{binfo['gen_s']} fwd {binfo['fwd_s']}) pad_diff {binfo['pad_diff']} clients {n_clients}", flush=True)
                with self.cond:   # 수정(2026-11-26): stats 응답과 같은 잠금
                    self.n_batches += 1
                    self.n_rows += len(take)
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                print(f"[teacher-server] 배치 실패: {msg}", flush=True)
                for q in take:
                    q.result = dict(ok=False, error=f"교사 서버 배치 실패: {msg}")
                if "CUDA" in msg or "cuda" in msg:
                    fatal = msg
            for q in take:
                q.done.set()
            with self.cond:
                self.t_free = time.time()
            if fatal:
                print("[teacher-server] CUDA 오류 → 서버 종료", flush=True)
                self.shutdown(f"CUDA 오류로 서버 종료: {fatal}")
                os._exit(2)

    def shutdown(self, why="서버 종료"):
        with self.cond:
            self.stopping = True
            for q in self.queue:
                q.result = dict(ok=False, error=why)
                q.done.set()
            self.queue = []
            conns = list(self.conns.values())
            self.cond.notify_all()
        for c in conns:
            try:
                c.close()
            except Exception:
                pass
        try:
            os.unlink(self.sock_path)
        except OSError:
            pass

    def serve(self):
        from multiprocessing.connection import Listener
        d = os.path.dirname(os.path.abspath(self.sock_path))
        os.makedirs(d, exist_ok=True)
        if os.path.exists(self.sock_path):
            raise RuntimeError(f"소켓 {self.sock_path} 이 이미 있다(다른 서버가 쓰는 중이거나 지난 실행 잔여 — 확인 후 지울 것)")
        old = os.umask(0o077)
        try:
            listener = Listener(self.sock_path, family="AF_UNIX", authkey=self.authkey)
        finally:
            os.umask(old)

        def on_sig(signum, _frame):
            print(f"[teacher-server] 신호 {signum} → 종료(대기 요청 오류 회신, 소켓 삭제)", flush=True)
            self.shutdown(f"서버 종료(신호 {signum})")
            os._exit(0)

        signal.signal(signal.SIGTERM, on_sig)
        signal.signal(signal.SIGINT, on_sig)
        threading.Thread(target=self._accept_loop, args=(listener,), daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()
        print(f"[teacher-server] READY {json.dumps(self.info, ensure_ascii=False)} socket {self.sock_path}", flush=True)
        while True:
            time.sleep(3600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", required=True, choices=["A", "B"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--cache_root", default=os.path.join(TB._REPO, "data", "bench2drive", "laq_cache"))
    ap.add_argument("--layer", type=int, default=18)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--max_wait", type=float, default=30.0, help="첫 대기 요청이 이 시간(초) 넘게 기다리면 모인 만큼 바로 배치")
    ap.add_argument("--max_batch", type=int, default=0, help="0 = gen_batch(16)")
    ap.add_argument("--active_window", type=float, default=300.0, help="이 시간(초) 안에 요청한 연결만 배치 대기 대상")
    ap.add_argument("--pad_mode", default="replica", choices=["replica", "none"],
                    help="replica = 16 행 미만이면 행 0 복제로 채움(캐시와 비트 동일 조건). none 은 시험 전용")
    ap.add_argument("--log", default=None, help="행·배치 기록 jsonl")
    ap.add_argument("--no_warmup", action="store_true", help="시험 전용: 소켓 열기 전 16 행 예열 생략")
    ap.add_argument("--test_fail_after", type=int, default=None, help="시험 전용: N 배치 뒤 다음 배치 도중 강제 종료")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    T = BatchedTeacherB2D(a.model, a.fold, device="cuda", layer=a.layer, dtype=a.dtype, attn=a.attn, cache_root=a.cache_root)
    if not a.no_warmup:   # 수정(2026-11-18, 검토): 소켓을 열기 전에 최대 메모리 예약(실행 스크립트가 소켓 생긴 뒤 여유 메모리를 잰다)
        print(f"[teacher-server] warmup {json.dumps(T.warmup())}", flush=True)
    if a.pad_mode != "replica":
        print("[teacher-server][경고] pad_mode none — 16 행 미만 배치는 캐시와 다를 수 있다(시험 전용)", flush=True)
    TeacherServer(T, a.socket, authkey_from_env(), max_wait=a.max_wait, max_batch=a.max_batch or None, pad_mode=a.pad_mode,
                  log_path=a.log, fail_after=a.test_fail_after, active_window=a.active_window).serve()


if __name__ == "__main__":
    main()
