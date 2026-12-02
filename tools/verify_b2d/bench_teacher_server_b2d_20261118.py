# 수정(2026-11-18): 새 파일 — 교사 서버(laq_teacher_server_b2d_20261118.py) 처리량·지연·견고성 시험(GPU0 공유).
#   서버는 이 스크립트가 setsid 로 띄우고(자기 PGID), 끝나면 그 PGID 에만 SIGTERM 을 보낸다.
#   bench  : N 개 요청자 프로세스(에이전트 대역, 클라이언트 = 에이전트가 쓸 laq_teacher_client_b2d_20261118.TeacherClientB2D)가
#            각자 M 회 연달아(--think 초 쉬고) 요청. 요청 = 이 교사가 학습 안 한 val 표본(실제 영상·캐시 프롬프트와 같은 문장).
#            돌아온 qwen_hidden·생성 토큰을 캐시 파일과 비트 비교(소켓 경유 끝-끝 동일성). N 목록을 한 서버로 차례로 잰다.
#   robust : (1) 시한 초과 → 예외, 이후 호출도 즉시 예외  (2) 잘못된 입력(자차 줄 불일치) → 그 요청만 오류, 서버 계속
#            (3) fold 불일치 hello → 생성자 예외  (4) 서버 없음 → 연결 시한 뒤 예외  (5) 서버 PGID SIGTERM(요청 처리 중)
#            → 클라이언트 즉시 예외·소켓 삭제·프로세스 없음  (6) 서버 강제 종료(--test_fail_after, 배치 도중 os._exit) → 예외(멈춤 없음)
import argparse
import json
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEAM = os.path.join(REPO, "bench2drive", "leaderboard", "team_code")
sys.path.insert(0, TEAM)
import numpy as np  # noqa: E402

SERVER = os.path.join(TEAM, "laq_teacher_server_b2d_20261118.py")
CACHE = os.path.join(REPO, "data", "bench2drive", "laq_cache")


def ego_from_raw(es):   # tools/verify_b2d/test_teacher_builder_b2d.ego_from_raw 와 같은 식
    raw = es["raw"]
    return (max(float(raw["ego_vel"][0]), 0.0), float(raw["ego_accel"][0]), 1.0 * float(raw["ego_rot"][2]))


def select_samples(fold, n):
    """이 교사가 만든 val 캐시 표본 중 빌더 프롬프트 == 캐시 프롬프트인 것 n 개(clip 이 겹치지 않게 먼저)."""
    import laq_teacher_builder_b2d as TB
    E = TB._mods()
    idx = E.read_all_index(__import__("pathlib").Path(CACHE))
    items, _, _ = E.assigned(fold, str(E.BS.B2D_FOLD_FILE))
    rng = np.random.RandomState(1118)
    val = [r for p, r in items if p.startswith("val") and r["token"] in idx and idx[r["token"]]["teacher"] == fold]
    val = [val[i] for i in rng.permutation(len(val))]
    out, seen = [], set()
    for pass_ in (0, 1):
        for r in val:
            if len(out) >= n:
                break
            if r["token"] in {o["token"] for o in out} or (pass_ == 0 and r["scene_token"] in seen):
                continue
            tp = np.asarray(r["target_point"], np.float32)
            text, _ = TB.user_text(r["command"]["raw"], tp, ego_from_raw(r["ego_status"]))
            if text != r["prompt"]["user"]:
                continue   # 목표점 3 자리 저장 반올림 경계 표본(빌더 시험 (A) 참조) — 캐시 비교가 목적이라 제외
            seen.add(r["scene_token"])
            out.append(dict(token=r["token"], rec=r, gen_ids=idx[r["token"]]["gen_ids"]))
    return out


def _worker(wid, samples, sock, fold, model, calls, think, timeout, barrier, q):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    torch.set_num_threads(1)
    import laq_teacher_client_b2d_20261118 as C
    sys.path.insert(0, os.path.join(REPO, "tools", "vla_teacher"))
    import laq_teacher_builder_b2d as TB
    S = None
    try:
        cl = C.TeacherClientB2D(sock, fold, model, device="cpu", timeout_s=timeout, route=f"bench{wid}")
    except Exception as e:
        barrier.wait()
        q.put(dict(wid=wid, error=f"connect {e}"))
        return
    TB._mods()
    S = sys.modules["sft_common"]
    barrier.wait()
    recs = []
    for k in range(calls):
        s = samples[k % len(samples)]
        r = s["rec"]
        imgs = S.load_images(r, True, "prev_first", 6)
        tp = np.asarray(r["target_point"], np.float64)
        tick = dict(pos=np.zeros(2), target_xy=np.array([tp[0], -tp[1]]), compass=0.0, command=r["command"]["raw"])
        t0 = time.time()
        try:
            out = cl(float(k) * 0.5, cams=imgs[6:], cams_prev=imgs[:6], prev_available=True, tick_data=tick, ego=ego_from_raw(r["ego_status"]))
        except Exception as e:
            recs.append(dict(k=k, error=f"{type(e).__name__}: {e}", t_end=time.time()))
            break
        dt = time.time() - t0
        h = out["qwen_hidden"][0]
        ref = torch.cat([torch.load(os.path.join(CACHE, f, f"{s['token']}.pt"), map_location="cpu", weights_only=True)["hidden"]
                         for f in TB.TEACHER_CACHE_FOLDERS], 0)
        tok_ok = out["teacher_info"]["gen_ids"] == s["gen_ids"]
        eq = bool(torch.equal(h, ref)) and tok_ok
        recs.append(dict(k=k, token=s["token"], lat=round(dt, 3), t_start=t0, t_end=time.time(), bit_equal=eq, tok_ok=tok_ok,
                         maxabs=0.0 if eq else float((h.float() - ref.float()).abs().max()), server=cl.call_log[-1]["server"]))
        if think:
            time.sleep(think)
    cl.close()
    q.put(dict(wid=wid, recs=recs))


def start_server(fold, model, sock, log, extra=()):
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    p = subprocess.Popen([sys.executable, SERVER, "--fold", fold, "--model", model, "--socket", sock, "--log", log + ".jsonl", *extra],
                         stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True, env=env)
    t0 = time.time()
    while not os.path.exists(sock):
        if p.poll() is not None:
            raise RuntimeError(f"서버 시작 실패(exit {p.returncode}) — {log}")
        if time.time() - t0 > 600:
            raise RuntimeError("서버 600 s 안에 준비 안 됨")
        time.sleep(1)
    print(f"[bench] 서버 pid {p.pid} (PGID {os.getpgid(p.pid)}) 준비 {time.time() - t0:.1f}s", flush=True)
    return p


def stop_server(p, sock):
    try:
        os.killpg(p.pid, signal.SIGTERM)   # setsid 로 띄운 자기 서버 PGID 만
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    return dict(exit=p.returncode, socket_removed=not os.path.exists(sock))


def run_bench(a, model):
    samples = select_samples(a.fold, max(a.clients_list) * a.calls)
    print(f"[bench] 표본 {len(samples)} (clip {len({s['rec']['scene_token'] for s in samples})})", flush=True)
    srv = start_server(a.fold, model, a.socket, a.server_log, ["--max_wait", str(a.max_wait)])
    res = dict(fold=a.fold, runs=[])
    ctx = mp.get_context("spawn")
    try:
        for N in a.clients_list:
            barrier = ctx.Barrier(N + 1)
            q = ctx.Queue()
            ps = [ctx.Process(target=_worker, args=(w, samples[w * a.calls:(w + 1) * a.calls], a.socket, a.fold, model, a.calls,
                                                   a.think, a.timeout, barrier, q)) for w in range(N)]
            for p in ps:
                p.start()
            barrier.wait()
            t0 = time.time()
            outs = [q.get() for _ in ps]
            wall = time.time() - t0
            for p in ps:
                p.join()
            recs = [r for o in outs for r in o.get("recs", [])]
            errs = [o.get("error") for o in outs if o.get("error")] + [r["error"] for r in recs if "error" in r]
            ok = [r for r in recs if "error" not in r]
            lat = [r["lat"] for r in ok]
            bs = [r["server"]["batch_n"] for r in ok]
            run = dict(N=N, calls_per_client=a.calls, think_s=a.think, wall_s=round(wall, 1), n_ok=len(ok), errors=errs,
                       calls_per_s=round(len(ok) / wall, 4), s_per_call=round(wall / max(len(ok), 1), 2),
                       lat_mean=round(float(np.mean(lat)), 2) if lat else None, lat_p50=round(float(np.median(lat)), 2) if lat else None,
                       lat_max=round(max(lat), 2) if lat else None, batch_n_mean=round(float(np.mean(bs)), 2) if bs else None,
                       gpu_batch_s_mean=round(float(np.mean([r["server"]["batch_s"] for r in ok])), 2) if ok else None,
                       prep_s_mean=round(float(np.mean([r["server"]["prep_s"] for r in ok])), 2) if ok else None,
                       queue_s_mean=round(float(np.mean([r["server"]["queue_s"] for r in ok])), 2) if ok else None,
                       bit_equal=sum(r["bit_equal"] for r in ok), max_abs=max([r["maxabs"] for r in ok], default=None))
            res["runs"].append(run)
            print(f"[bench] {json.dumps(run, ensure_ascii=False)}", flush=True)
            json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    finally:
        res["stop"] = stop_server(srv, a.socket)
        json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"[bench] 종료 {res['stop']}", flush=True)


def _bg_call(sock, fold, model, sample, timeout, q):
    import laq_teacher_client_b2d_20261118 as C
    import laq_teacher_builder_b2d as TB
    TB._mods()
    S = sys.modules["sft_common"]
    r = sample["rec"]
    imgs = S.load_images(r, True, "prev_first", 6)
    tp = np.asarray(r["target_point"], np.float64)
    tick = dict(pos=np.zeros(2), target_xy=np.array([tp[0], -tp[1]]), compass=0.0, command=r["command"]["raw"])
    t0 = time.time()
    try:
        cl = C.TeacherClientB2D(sock, fold, model, device="cpu", timeout_s=timeout)
        q.put(dict(phase="sent", t=time.time()))
        cl(0.0, cams=imgs[6:], cams_prev=imgs[:6], prev_available=True, tick_data=tick, ego=ego_from_raw(r["ego_status"]))
        q.put(dict(phase="done", ok=True, sec=round(time.time() - t0, 2)))
    except Exception as e:
        q.put(dict(phase="done", ok=False, error=f"{type(e).__name__}: {e}", t_err=time.time(), sec=round(time.time() - t0, 2)))


def run_robust(a, model):
    import laq_teacher_client_b2d_20261118 as C
    import laq_teacher_builder_b2d as TB
    TB._mods()
    S = sys.modules["sft_common"]
    samples = select_samples(a.fold, 2)
    R = dict(fold=a.fold, tests={})

    def rec(name, ok, detail):
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} — {json.dumps(detail, ensure_ascii=False)[:500]}", flush=True)
        R["tests"][name] = dict(pass_=bool(ok), detail=detail)
        json.dump(R, open(a.out, "w"), indent=1, ensure_ascii=False)

    r = samples[0]["rec"]
    imgs = S.load_images(r, True, "prev_first", 6)
    tp = np.asarray(r["target_point"], np.float64)
    tick = dict(pos=np.zeros(2), target_xy=np.array([tp[0], -tp[1]]), compass=0.0, command=r["command"]["raw"])
    kw = dict(cams=imgs[6:], cams_prev=imgs[:6], prev_available=True, tick_data=tick, ego=ego_from_raw(r["ego_status"]))

    # (4) 서버 없음
    t0 = time.time()
    try:
        C.TeacherClientB2D(a.socket + ".none", a.fold, model, device="cpu", connect_timeout_s=5)
        rec("no_server", False, "예외 없음")
    except C.TeacherServerError as e:
        rec("no_server: 연결 시한 5 s 뒤 예외", 4 <= time.time() - t0 < 15, dict(sec=round(time.time() - t0, 1), error=str(e)[:200]))

    srv = start_server(a.fold, model, a.socket, a.server_log, ["--max_wait", "2"])
    try:
        # (3) fold 불일치
        other = "B" if a.fold == "A" else "A"
        try:
            C.TeacherClientB2D(a.socket, other, model, device="cpu")
            rec("hello_fold_mismatch", False, "예외 없음")
        except C.TeacherServerError as e:
            rec("hello_fold_mismatch: fold 다르면 생성자 예외", "fold" in str(e), dict(error=str(e)))
        # (2) 잘못된 입력 → 그 요청만 오류, 같은 연결로 다음 요청 정상
        cl = C.TeacherClientB2D(a.socket, a.fold, model, device="cpu", timeout_s=600)
        try:
            cl(0.0, **kw, ego_line="Ego: wrong line")
            rec("bad_input", False, "예외 없음")
        except C.TeacherServerError as e:
            t1 = time.time()
            out = cl(0.5, **kw)
            rec("bad_input: 자차 줄 불일치 요청만 오류, 같은 연결 다음 요청 정상", "자차 줄 불일치" in str(e) and out["qwen_hidden"].shape[1] > 0,
                dict(error=str(e)[:200], next_call_s=round(time.time() - t1, 1), batch_n=cl.call_log[-1]["server"]["batch_n"]))
        # (1) 시한 초과
        cl2 = C.TeacherClientB2D(a.socket, a.fold, model, device="cpu", timeout_s=5)
        t1 = time.time()
        try:
            cl2(1.0, **kw)
            rec("timeout", False, "예외 없음")
        except C.TeacherServerError as e:
            dt = time.time() - t1
            t2 = time.time()
            try:
                cl2(1.5, **kw)
                again = "예외 없음"
            except C.TeacherServerError as e2:
                again = str(e2)
            rec("timeout: 5 s 시한 → 예외, 이후 호출 즉시 예외", 4.5 <= dt < 15 and "끊겼다" in again and time.time() - t2 < 1,
                dict(sec=round(dt, 1), error=str(e)[:120], again=again[:120]))
        time.sleep(1)
        # (5) 처리 중 SIGTERM(자기 서버 PGID) → 클라이언트 즉시 예외, 소켓 삭제, 프로세스 없음
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=_bg_call, args=(a.socket, a.fold, model, samples[1], 600, q))
        p.start()
        assert q.get(timeout=300)["phase"] == "sent"
        time.sleep(10)   # 배치 계산 중
        t_kill = time.time()
        st = stop_server(srv, a.socket)
        d = q.get(timeout=120)
        p.join()
        alive = subprocess.run(["pgrep", "-g", str(srv.pid)], capture_output=True, text=True).stdout.split()
        rec("sigterm: 처리 중 PGID SIGTERM → 클라이언트 예외·소켓 삭제·그룹 프로세스 0",
            (not d["ok"]) and d["t_err"] - t_kill < 10 and st["socket_removed"] and not alive,
            dict(client=d, err_after_kill_s=round(d.get("t_err", 0) - t_kill, 2), stop=st, alive=alive))
    finally:
        if srv.poll() is None:
            stop_server(srv, a.socket)
    # (6) 배치 도중 서버 강제 종료(os._exit) → 클라이언트 예외(멈춤 없음)
    srv = start_server(a.fold, model, a.socket, a.server_log, ["--max_wait", "2", "--test_fail_after", "0"])
    try:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        p = ctx.Process(target=_bg_call, args=(a.socket, a.fold, model, samples[1], 600, q))
        p.start()
        q.get(timeout=300)
        d = q.get(timeout=300)
        p.join()
        srv.wait(timeout=60)
        rec("crash: 배치 도중 서버 os._exit → 클라이언트 예외(멈춤 없음)", (not d["ok"]) and d["sec"] < 60,
            dict(client=d, server_exit=srv.returncode))
    finally:
        if srv.poll() is None:
            stop_server(srv, a.socket)
        try:
            os.unlink(a.socket)   # os._exit 로 죽은 서버는 소켓 파일을 남긴다(다음 서버 기동은 이를 거부 — 운영 시 수동 확인)
        except OSError:
            pass
    R["fails"] = [k for k, v in R["tests"].items() if not v["pass_"]]
    json.dump(R, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("ALL PASS" if not R["fails"] else f"FAIL {R['fails']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["bench", "robust"])
    ap.add_argument("--fold", required=True, choices=["A", "B"])
    ap.add_argument("--socket", required=True)
    ap.add_argument("--server_log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clients", default="1,4,8,16")
    ap.add_argument("--calls", type=int, default=2)
    ap.add_argument("--think", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--max_wait", type=float, default=30)
    a = ap.parse_args()
    a.clients_list = [int(x) for x in a.clients.split(",")]
    model = os.path.join(REPO, "results", "vla_teacher", "b2d", f"b2d_merged_fold{a.fold}_qa")
    (run_bench if a.mode == "bench" else run_robust)(a, model)


if __name__ == "__main__":
    main()
