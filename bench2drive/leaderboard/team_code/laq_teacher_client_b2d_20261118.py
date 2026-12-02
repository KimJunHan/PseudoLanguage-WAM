# 수정(2026-11-18): 새 파일 — B2D 폐쇄루프 온라인 교사 "클라이언트"(laq_teacher_server_b2d_20261118.py 에 요청).
#   에이전트(hipad_b2d_laq_teacher_agent.py) 소스는 그대로 두고 환경변수만 바꿔 쓴다:
#     LAQ_TEACHER_BUILDER=laq_teacher_client_b2d_20261118:build
#     LAQ_TEACHER_SERVER_SOCKET=<서버 --socket 경로>      (필수)
#     LAQ_TEACHER_FOLD / LAQ_TEACHER_MODEL                (필수 — 서버 hello 회신의 fold·모델 폴더와 같아야 함, 다르면 setup 에서 실패)
#     LAQ_TEACHER_TIMEOUT_S        요청 1 회 응답 시한(기본 540 s — 수정(2026-11-18, 검토): 평가기 에이전트 감시 600 s(--timeout 기본)보다
#                                  짧게 해 교사 지연이 '교사 서버 응답 시한 초과' 로 원인이 드러나게). 넘기면 예외(경로 실패 → 재시작 규칙)
#     LAQ_TEACHER_LAYER / DTYPE / ATTN (/ GEN_BATCH / FWD_BATCH) 빌더와 같은 기본값(18 / bf16 / sdpa)으로 서버 hello 값과 대조
#     LAQ_TEACHER_CONNECT_TIMEOUT_S 서버 연결 대기(기본 300 s, 서버 적재 중일 수 있음)
#     LAQ_TEACHER_LOG              호출별 기록 jsonl(선택, 빌더와 같은 필드 + 서버 배치 정보)
#   계약은 laq_teacher_builder_b2d.build 와 같다: build(device) → callable(sim_t, *, cams, cams_prev, prev_available, tick_data,
#   ego, ego_line) → dict(qwen_hidden (1,L,D) bf16, qwen_mask (1,L) uint8, qwen_type (1,L) int64 — device 로 옮김, ego_line, teacher_info).
#   명령 값·목표점은 빌더의 같은 함수(command_value, target_point_from_tick)로 여기서 만들고, 프롬프트 문장(user_text)·자차 줄 대조는
#   서버가 빌더의 같은 함수로 한다. 영상은 PIL → RGB uint8 배열로 보낸다(무손실, 서버가 Image.fromarray 로 되돌림).
#   서버가 죽거나 연결이 끊기면 EOF/OSError → RuntimeError(멈추지 않음). 시한 초과면 연결을 닫고 그 뒤 호출도 모두 실패.
#   수정(2026-11-18, 검토): build() 경로(에이전트)는 기본으로 교사 서버 오류(연결 실패·끊김·시한 초과·hello 불일치·서버 오류 회신)를
#     예외로 올리지 않고 표준오류·LAQ_TEACHER_FATAL_MARKER 파일에 원인을 쓴 뒤 os._exit(75) 로 평가기 프로세스째 끝낸다.
#     예외로 올리면 평가기가 그 경로를 'Failed - Agent crashed' 로 기록하고 다음 경로로 넘어가 교사 없는 경로가 채점되기 때문이다
#     (평가기는 경로가 끝날 때만 기록을 쓰므로 프로세스째 끝나면 그 경로는 기록되지 않고 재개 때 다시 돈다).
#     실행 스크립트(run_eval_b2d_laq_teacher_server_20261118.sh)는 rc 75 또는 표식 파일을 보고 전체 실행을 실패로 끝낸다.
#     LAQ_TEACHER_FATAL_EXIT=0 이면 종전처럼 TeacherServerError 예외(시험용).
FATAL_RC = 75
import json
import os
import sys
import threading
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import laq_teacher_builder_b2d as TB  # noqa: E402  (모듈 적재 시 numpy 만 씀 — 교사 모델·캐시 모듈은 적재하지 않음)

PROTO = "laq-b2d-teacher-server/1"
DEFAULT_AUTHKEY = b"laq-b2d-teacher-20261118"

_SINGLETON = {}
_LOCK = threading.Lock()


class TeacherServerError(RuntimeError):
    pass


class TeacherClientB2D:
    def __init__(self, sock_path, fold, model_dir, device="cuda", timeout_s=540.0, connect_timeout_s=300.0, log_path=None,
                 authkey=None, route=None, expect=None):
        from multiprocessing.connection import Client
        self.sock_path, self.fold, self.model_dir = sock_path, fold, os.path.realpath(model_dir)
        self.device, self.timeout_s, self.log_path, self.route = device, float(timeout_s), log_path, route
        key = authkey or os.environ.get("LAQ_TEACHER_SERVER_AUTHKEY", DEFAULT_AUTHKEY.decode()).encode()
        t0, last = time.time(), None
        self.conn = None
        while self.conn is None:
            try:
                self.conn = Client(sock_path, family="AF_UNIX", authkey=key)
            except (FileNotFoundError, ConnectionRefusedError) as e:   # 서버 적재 중(소켓 아직 없음)
                last = e
                if time.time() - t0 > float(connect_timeout_s):
                    raise TeacherServerError(f"교사 서버 {sock_path} 연결 실패({connect_timeout_s} s): {e}") from e
                time.sleep(2.0)
        self.broken = None
        info = self._rpc(dict(op="hello"), timeout=60.0)["info"]
        if info.get("proto") != PROTO:
            raise TeacherServerError(f"서버 프로토콜 {info.get('proto')} != {PROTO}")
        if info.get("fold") != fold:
            raise TeacherServerError(f"서버 fold {info['fold']} != LAQ_TEACHER_FOLD {fold}")
        if info.get("model_dir") != self.model_dir:
            raise TeacherServerError(f"서버 모델 {info['model_dir']} != LAQ_TEACHER_MODEL {self.model_dir}")
        # 수정(2026-11-18, 검토): fold·모델 폴더 외에 층·자료형·어텐션 구현(·지정 시 생성/순전파 배치)도 대조 — 빌더 build() 와 같은 환경변수·기본값
        for k, v in (expect or {}).items():
            if v is None or k.startswith("_"):
                continue
            if info.get(k) != v:
                raise TeacherServerError(f"서버 {k}={info.get(k)!r} != 클라이언트 기대 {v!r} (LAQ_TEACHER_* 설정 불일치)")
        if info.get("cache_check") is None:
            if (expect or {}).get("_require_cache_check", True):
                raise TeacherServerError("서버가 캐시 _meta 대조 없이 떠 있다 — 클라이언트 LAQ_TEACHER_CACHE_ROOT 가 none 이 아니면 거부")
            print("[LaQ-teacher-client][경고] 서버가 캐시 _meta 대조 없이 떠 있다(LAQ_TEACHER_CACHE_ROOT=none)", flush=True)
        self.server_info = info
        if not all(k in info for k in ("gen_batch", "fwd_batch")):   # 수정(2026-11-18, 검토): 형식 이상도 교사 서버 오류로(치명 종료 경로)
            raise TeacherServerError(f"서버 hello 회신에 gen_batch/fwd_batch 가 없다: {sorted(info)}")
        self.gen_batch, self.fwd_batch = info["gen_batch"], info["fwd_batch"]
        self.n_calls = 0
        self.call_log = []
        print(f"[LaQ-teacher-client] 서버 {sock_path} pid {info.get('pid')} fold {fold} gen {self.gen_batch} fwd {self.fwd_batch} "
              f"pad {info.get('pad_mode')} max_wait {info.get('max_wait')}", flush=True)   # 수정(2026-11-18, 검토): 진단용 키는 .get

    def _rpc(self, msg, timeout):
        if self.broken:
            raise TeacherServerError(f"교사 서버 연결이 이미 끊겼다: {self.broken}")
        try:
            self.conn.send(msg)
            if not self.conn.poll(timeout):
                self.broken = f"응답 시한 {timeout} s 초과"
                self.conn.close()
                raise TeacherServerError(f"교사 서버 응답 시한 {timeout} s 초과")
            rep = self.conn.recv()
        except TeacherServerError:
            raise
        except (EOFError, OSError) as e:   # 서버 죽음·소켓 닫힘 → 오류(멈추지 않음)
            self.broken = f"{type(e).__name__}: {e}"
            raise TeacherServerError(f"교사 서버 연결 끊김(서버 종료/충돌?): {type(e).__name__}: {e}") from e
        if not rep.get("ok"):
            raise TeacherServerError(f"교사 서버 오류: {rep.get('error')}")
        return rep

    def __call__(self, sim_t, *, cams, cams_prev, prev_available, tick_data, ego, ego_line=None):
        t0 = time.time()
        cmd = TB.command_value(tick_data["command"])
        tp = TB.target_point_from_tick(tick_data)
        if ego is None or len(ego) != 3:
            raise ValueError(f"ego 는 (speed, accel, yaw) 3 값이어야 한다: {ego!r}")
        if len(cams) != TB.N_CAMS or len(cams_prev) != TB.N_CAMS:
            raise ValueError(f"영상 수 현재 {len(cams)} / 직전 {len(cams_prev)} != {TB.N_CAMS}")
        imgs = [np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8)) for im in list(cams_prev) + list(cams)]
        rep = self._rpc(dict(op="infer", sim_t=float(sim_t), command=cmd, target_point=tp, ego=[float(v) for v in ego],
                             ego_line=ego_line, prev_available=bool(prev_available), imgs=imgs, route=self.route),
                        timeout=self.timeout_s)
        import torch
        dev = self.device
        h = torch.from_numpy(np.ascontiguousarray(rep["qwen_hidden_bf16_as_i16"])).view(torch.bfloat16)   # 같은 비트 → bf16
        out = dict(qwen_hidden=h[None].to(dev), qwen_mask=torch.from_numpy(rep["qwen_mask"])[None].to(dev),
                   qwen_type=torch.from_numpy(rep["qwen_type"])[None].to(dev), ego_line=rep["ego_line"], teacher_info=rep["teacher_info"])
        ti, sv = rep["teacher_info"], rep["server"]
        rec = dict(sim_t=float(sim_t), command=cmd, target_point=[float(v) for v in tp], ego=[float(v) for v in ego],
                   prev_available=bool(prev_available), sec=round(time.time() - t0, 3), gen_sha=ti["gen_sha"],
                   layout_ok=ti["layout_ok"], replica_gen_diff=int(ti["replica_gen_diff"]), server=sv)
        self.n_calls += 1
        self.call_log = self.call_log[-999:] + [rec]
        if self.log_path:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return out

    def stats(self):
        return self._rpc(dict(op="stats"), timeout=30.0)

    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass


def _fatal(e):
    """수정(2026-11-18, 검토): 교사 서버 오류 → 원인 기록 후 프로세스 즉시 종료(rc 75). 평가기의 경로 기록이 남지 않게 한다."""
    msg = f"[LaQ-teacher-client][치명] 교사 서버 오류 — 평가기 프로세스를 rc {FATAL_RC} 로 끝낸다(경로 기록 안 남김): {type(e).__name__}: {e}"
    try:
        sys.stderr.write(msg + "\n"); sys.stderr.flush(); sys.stdout.flush()
    except Exception:
        pass
    mk = os.environ.get("LAQ_TEACHER_FATAL_MARKER")
    if mk:
        try:
            with open(mk, "a") as fh:
                fh.write(json.dumps(dict(time=time.strftime("%F %T"), pid=os.getpid(), route=os.environ.get("ROUTES_SUBSET"),
                                         error=f"{type(e).__name__}: {e}"), ensure_ascii=False) + "\n")
        except Exception:
            pass
    os._exit(FATAL_RC)


class _FatalWrap:
    """build() 가 돌려주는 호출자: TeacherServerError 면 _fatal (그 밖의 예외 — 입력 검사 등 — 는 그대로 올림)."""

    def __init__(self, client):
        self.client = client

    def __call__(self, *a, **k):
        try:
            return self.client(*a, **k)
        except TeacherServerError as e:
            _fatal(e)

    def __getattr__(self, name):
        return getattr(self.client, name)


def build(device="cuda"):
    """에이전트 계약 진입점(laq_teacher_builder_b2d.build 와 같음). 같은 프로세스에서는 연결 하나를 재사용한다."""
    if os.environ.get("LAQ_TEACHER_FATAL_EXIT", "1") == "1":   # 수정(2026-11-18, 검토)
        try:
            return _FatalWrap(_build(device))
        except TeacherServerError as e:
            _fatal(e)
    return _build(device)


def _build(device="cuda"):
    sock = os.environ.get("LAQ_TEACHER_SERVER_SOCKET")
    fold = os.environ.get("LAQ_TEACHER_FOLD")
    model = os.environ.get("LAQ_TEACHER_MODEL")
    if not sock or not fold or not model:
        raise RuntimeError("LAQ_TEACHER_SERVER_SOCKET·LAQ_TEACHER_FOLD·LAQ_TEACHER_MODEL 이 모두 필요하다")
    gb, fb = os.environ.get("LAQ_TEACHER_GEN_BATCH") or None, os.environ.get("LAQ_TEACHER_FWD_BATCH") or None
    expect = dict(layer=int(os.environ.get("LAQ_TEACHER_LAYER", "18")),       # 수정(2026-11-18, 검토): 빌더 build() 와 같은 이름·기본값
                  dtype=os.environ.get("LAQ_TEACHER_DTYPE", "bf16"), attn=os.environ.get("LAQ_TEACHER_ATTN", "sdpa"),
                  gen_batch=int(gb) if gb else None, fwd_batch=int(fb) if fb else None,
                  _require_cache_check=str(os.environ.get("LAQ_TEACHER_CACHE_ROOT", "")).lower() != "none")
    cfg = dict(sock_path=sock, fold=fold, model_dir=model, device=device, expect=expect,
               timeout_s=float(os.environ.get("LAQ_TEACHER_TIMEOUT_S", "540")),
               connect_timeout_s=float(os.environ.get("LAQ_TEACHER_CONNECT_TIMEOUT_S", "300")),
               log_path=os.environ.get("LAQ_TEACHER_LOG") or None, route=os.environ.get("ROUTES_SUBSET") or None)
    key = json.dumps(cfg, sort_keys=True)
    with _LOCK:
        c = _SINGLETON.get(key)
        if c is None or c.broken:
            if _SINGLETON and c is None:
                raise RuntimeError("같은 프로세스에서 다른 교사 서버 설정으로 다시 만들려 한다 — 하나만 허용")
            _SINGLETON[key] = TeacherClientB2D(**cfg)
        return _SINGLETON[key]
