# 수정(2026-11-26): 새 파일 — 교사 서버 토크나이저 경합("RuntimeError: Already borrowed", fold A 11-26 03:32 중단) 재현·수정 확인 시험(CPU 전용).
#   옛 서버(laq_teacher_server_b2d_20261118)와 고친 서버(laq_teacher_server_b2d_20261126)의 실제 코드(prepare·infer_batch·_row·
#   TeacherServer._handle/_worker)를 그대로 돌리되, 모델만 CPU 가짜로 바꾼다(가짜 generate = 입력 뒤에 고정 547 토큰, 가짜 층 = 0 은닉).
#   토크나이저·프로세서는 실제 fold 교사 폴더의 것(S.make_processor, 왼쪽 패딩) — 경합 대상이 바로 이 객체다.
#   _row 는 가짜 생성 토큰이라 문법 검사에서 'layout_bad' 로 끝나는데, 그 전에 tok.decode·analyse_answer(토크나이저 인코딩)를 이미 거친다
#   → 'layout_bad' 는 예상된 예외로 세고, 'Already borrowed' 만 경합으로 센다. 가짜 모델이라 결과 값 비교는 하지 않는다(값 동일은 GPU 시험이 확인).
#   방식:
#     direct  연결 스레드 대역 H 개가 cls.prepare 를 쉬지 않고 부르고, 작업 스레드 1 개가 cls.infer_batch(16 행)를 쉬지 않고 부름(가장 공격적).
#     server  실제 TeacherServer(소켓·_handle·_worker·_take_batch)를 띄우고 클라이언트 C 개가 infer 요청을 반복(사건과 같은 경로).
#   사용: CUDA_VISIBLE_DEVICES= python tools/verify_b2d/test_teacher_server_tok_race_b2d_20261126.py --impl old --mode direct --sec 120
import argparse
import importlib
import json
import os
import sys
import tempfile
import threading
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "bench2drive", "leaderboard", "team_code"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np  # noqa: E402
import torch  # noqa: E402
import laq_teacher_builder_b2d as TB  # noqa: E402

MODS = {"old": "laq_teacher_server_b2d_20261118", "new": "laq_teacher_server_b2d_20261126"}


class _Layer(torch.nn.Module):
    def __init__(self, D):
        super().__init__()
        self.D = D

    def forward(self, ids):
        return (torch.zeros(ids.shape[0], ids.shape[1], self.D, dtype=torch.bfloat16),)


class _FakeModel:
    """generate: 입력 뒤에 고정 생성 토큰(행마다 같음 → 채움 행 검사 통과). model.layers[layer-1] 은 0 은닉을 내는 층."""

    def __init__(self, gen_ids, n_layers, D):
        self.device = torch.device("cpu")
        self.gen_ids = torch.as_tensor(gen_ids, dtype=torch.long)
        self.model = type("M", (), {})()
        self.model.layers = [_Layer(D) for _ in range(n_layers)]

    def generate(self, input_ids=None, **kw):
        return torch.cat([input_ids, self.gen_ids[None].expand(input_ids.shape[0], -1)], 1)


def make_light(SV, fold):
    """실제 __init__ 은 2B 모델을 GPU 에 올리므로, 토크나이저 관련 속성만 같은 식으로 채운 가벼운 교사(모델은 가짜)."""
    E = TB._mods()
    S = sys.modules["sft_common"]
    model_dir = os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{fold}_qa")
    T = SV.BatchedTeacherB2D.__new__(SV.BatchedTeacherB2D)
    T.E, T.S, T.torch = E, S, torch
    meta = S.load_meta(model_dir)
    T.meta, T.model_dir, T.fold, T.layer = meta, model_dir, fold, 18
    T.dt, T.dtype_name, T.attn = torch.bfloat16, "bf16", "sdpa"
    T.proc = S.make_processor(model_dir, meta["pixels"])
    tok = T.proc.tokenizer
    tok.padding_side = "left"
    T.tok = tok
    T.template = E.LY.answer_template(tok)
    T.grammar = E.AGB.load(tok, E.AGB.MASK_FILE)
    ids_of = tok.convert_tokens_to_ids
    T.IMG, T.VEND, T.IMEND, T.EOT = (ids_of("<|image_pad|>"), ids_of("<|vision_end|>"), ids_of("<|im_end|>"), ids_of("<|endoftext|>"))
    T.sys0 = S.system_text({}, meta["system"])
    probe, _ = TB.user_text(4, (0.0, 10.0), (0.0, 0.0, 0.0))
    T.n_user = len(tok(probe, add_special_tokens=False)["input_ids"])
    T.L_ctx = E.LY.NUM_CAMS * E.LY.TOKENS_PER_CAM + T.n_user
    T.D = 64
    T.Ls = dict(context=T.L_ctx, **{k: len(T.template[k]) for k in E.LY.ANSWER_FOLDERS})
    T.gen_batch, T.fwd_batch, T.cache_check = 16, 4, None
    if hasattr(SV.BatchedTeacherB2D, "__init__") and "tok_lock" in SV.BatchedTeacherB2D.__init__.__code__.co_names:
        T.tok_lock = threading.Lock()      # 고친 판 __init__ 과 같은 두 속성
        T.PAD = tok.pad_token_id
    digit = ids_of("0")
    T.model = _FakeModel([digit] * E.LY.ANSWER_TOKENS, 28, T.D)
    # 가짜 2 차 순전파: 실제 lm_forward 대신 훅이 걸린 층을 부른다(층 출력 → 훅 → 은닉)
    S_fwd = S.lm_forward
    S.lm_forward = lambda model, batch, rope: model.model.layers[T.layer - 1](batch["input_ids"])
    return T, S_fwd


def request(rng, i, hw=(36, 64)):
    """hw: 연결 스레드 대역은 작은 영상(prepare 는 크기를 안 봄), 작업 스레드 배치 행은 실제 크기 900×1600(영상 토큰 수가 실제와 같게)."""
    cmd = int(rng.choice([1, 2, 3, 4, 5, 6]))
    return dict(op="infer", command=cmd, target_point=[float(rng.uniform(-20, 20)), float(rng.uniform(0, 60))],
                ego=[float(rng.uniform(0, 12)), float(rng.uniform(-2, 2)), float(rng.uniform(-0.3, 0.3))],
                imgs=[rng.randint(0, 255, (hw[0], hw[1], 3), dtype=np.uint8) for _ in range(2 * TB.N_CAMS)],
                sim_t=float(i) * 0.5, prev_available=True, route=f"stress_{i}")


def classify(msg, counts):
    if "Already borrowed" in msg:
        counts["already_borrowed"] += 1
    elif "layout_bad" in msg:
        counts["layout_bad_expected"] += 1
    else:
        counts["other"] += 1
        if counts["other"] <= 3:
            counts.setdefault("other_examples", []).append(msg[:300])


def run_direct(T, SV, a):
    counts = dict(prepare_calls=0, batch_calls=0, already_borrowed=0, layout_bad_expected=0, other=0)
    lock = threading.Lock()
    stop = time.time() + a.sec
    first = {}

    def handler(h):
        rng = np.random.RandomState(1000 + h)
        reqs = [request(rng, j) for j in range(8)]
        j = 0
        while time.time() < stop:
            try:
                T.prepare(reqs[j % 8])
                with lock:
                    counts["prepare_calls"] += 1
            except Exception as e:
                with lock:
                    counts["prepare_calls"] += 1
                    classify(f"prepare {type(e).__name__}: {e}", counts)
                    first.setdefault("t", round(time.time() - (stop - a.sec), 1))
                    first.setdefault("where", "prepare")
                    first.setdefault("tb", traceback.format_exc()[-1500:])
            j += 1
            if a.handler_sleep > 0:
                time.sleep(a.handler_sleep)   # 작업 스레드가 GIL 에 굶지 않게(배치가 실제로 끝까지 돌아 _row 까지 가도록)

    def worker():
        rng = np.random.RandomState(7)
        rows = []
        for j in range(16):
            imgs, text, _, _, _, _ = T.prepare(request(rng, j, (900, 1600)))
            rows.append((imgs, text))
        while time.time() < stop:
            try:
                T.infer_batch(rows, pad_mode="replica")
                with lock:
                    counts["batch_calls"] += 1
                    counts["batch_ok_unexpected"] = counts.get("batch_ok_unexpected", 0) + 1
            except Exception as e:
                with lock:
                    counts["batch_calls"] += 1
                    classify(f"infer_batch {type(e).__name__}: {e}", counts)
                    if "Already borrowed" in str(e):
                        first.setdefault("t", round(time.time() - (stop - a.sec), 1))
                        first.setdefault("where", "infer_batch")
                        first.setdefault("tb", traceback.format_exc()[-1500:])

    ths = [threading.Thread(target=handler, args=(h,)) for h in range(a.handlers)] + [threading.Thread(target=worker)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    counts["first_already_borrowed"] = first
    return counts


def run_server(T, SV, a):
    from multiprocessing.connection import Client
    d = tempfile.mkdtemp(prefix="laqts_race_")
    sock = os.path.join(d, "t.sock")
    key = b"race-test"
    # serve() 는 signal.signal 을 부르는데 주 스레드에서만 된다 — 시험은 serve 를 다른 스레드에서 돌리므로 신호 등록만 막는다(서버 코드는 그대로)
    SV.signal.signal = lambda *x, **k: None
    srv = SV.TeacherServer(T, sock, key, max_wait=0.2, active_window=60.0)
    threading.Thread(target=srv.serve, daemon=True).start()
    while not os.path.exists(sock):
        time.sleep(0.1)
    counts = dict(requests=0, ok=0, already_borrowed=0, layout_bad_expected=0, other=0)
    lock = threading.Lock()
    stop = time.time() + a.sec
    first = {}

    def client(c):
        rng = np.random.RandomState(2000 + c)
        conn = Client(sock, family="AF_UNIX", authkey=key)
        conn.send(dict(op="hello"))
        conn.recv()
        i = 0
        while time.time() < stop:
            conn.send(request(rng, i, (900, 1600)))
            rep = conn.recv()
            with lock:
                counts["requests"] += 1
                if rep.get("ok"):
                    counts["ok"] += 1
                else:
                    classify(rep.get("error", ""), counts)
                    if "Already borrowed" in rep.get("error", ""):
                        first.setdefault("t", round(time.time() - (stop - a.sec), 1))
                        first.setdefault("error", rep.get("error"))
            i += 1
        conn.close()

    ths = [threading.Thread(target=client, args=(c,)) for c in range(a.clients)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    counts["batches_done"] = srv.n_batches
    counts["first_already_borrowed"] = first
    srv.stopping = True
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True, choices=list(MODS))
    ap.add_argument("--mode", default="direct", choices=["direct", "server"])
    ap.add_argument("--fold", default="A", choices=["A", "B"])
    ap.add_argument("--sec", type=float, default=120.0)
    ap.add_argument("--handlers", type=int, default=8)
    ap.add_argument("--handler_sleep", type=float, default=0.002)
    ap.add_argument("--clients", type=int, default=32)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    SV = importlib.import_module(MODS[a.impl])
    T, _ = make_light(SV, a.fold)
    t0 = time.time()
    res = run_direct(T, SV, a) if a.mode == "direct" else run_server(T, SV, a)
    res = dict(impl=a.impl, module=SV.__file__, mode=a.mode, sec=a.sec, wall=round(time.time() - t0, 1), **res)
    print(json.dumps(res, ensure_ascii=False, indent=1), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    os._exit(0)


if __name__ == "__main__":
    main()
