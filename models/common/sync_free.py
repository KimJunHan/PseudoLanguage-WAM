# 수정(2026-10-15): 경로 이동 models/sync_free.py → models/common/sync_free.py (소스 정리).
# 수정(2026-10-10): 학습 속도 근본 수정 — 호스트↔GPU 동기화 제거용 도우미.
#   [원인] 1단계 프로파일에서 step 당 cudaStreamSynchronize 790 회(GPU 연산 0.52 s 대비 동기화 대기 0.92 s).
#   파이썬 상수/리스트 인덱스/numpy 정합 결과를 매 호출 GPU 로 복사(pageable H2D = 동기화)하는 코드가 대부분이었다.
#   [원칙] 값은 바꾸지 않는다. 상수는 기존과 같은 연산(CPU float32)으로 한 번 만들어 장치별로 캐시하고,
#   매 step 바뀌는 numpy 값은 고정 메모리(pinned)에서 비동기 복사한다(스트림 순서가 보장되므로 결과 동일).
import numpy as np
import torch

_CACHE = {}


def dev_const(ref, key, builder):
    """builder() 가 만드는 CPU 텐서를 ref 의 장치로 한 번만 옮겨 캐시한다(key 는 값을 결정하는 해시 가능 객체)."""
    k = (key, ref.device, ref.dtype)
    t = _CACHE.get(k)
    if t is None:
        t = builder().to(device=ref.device, dtype=ref.dtype)
        _CACHE[k] = t
    return t


def const_like(ref, values):
    """ref.new_tensor(values) 와 같은 값(같은 dtype 변환)을 장치별 캐시로 돌려준다."""
    key = tuple(np.asarray(values, dtype=np.float64).ravel().tolist()) + (np.asarray(values).shape,)
    return dev_const(ref, ("const",) + key, lambda: torch.tensor(values, dtype=ref.dtype))


def to_device_async(x, device, dtype=None):
    """numpy/리스트/CPU 텐서 → device. 고정 메모리 + non_blocking 이라 호스트가 GPU 를 기다리지 않는다."""
    t = torch.as_tensor(np.asarray(x) if not isinstance(x, torch.Tensor) else x, dtype=dtype)
    if t.device.type != "cpu" or torch.device(device).type != "cuda":
        # 수정(2026-11-05): 사용자 결정 "검토해서 연산시간 줄이자" — 목적지가 CUDA 가 아니면(CPU 시험 등) 고정 메모리를 쓰지 않는다.
        #   pin_memory() 는 CUDA 장치가 없으면 "No CUDA GPUs are available" 로 실패한다(검토 재현). 종전 호출부는 모두 CUDA 목적지라 동작 동일.
        return t.to(device=device)
    return t.pin_memory().to(device=device, non_blocking=True)


def gather_to_host(tensors):
    """# 수정(2026-11-09): 학습 속도 — 헝가리안 정합 비용 행렬을 det·map 디코더 전 층에서 모아 GPU→CPU 를 한 번으로(종전 층마다 1 회).
    tensors: 텐서 또는 None 의 리스트. 같은 dtype 끼리 1 차원으로 이어 붙여 dtype 당 한 번 .cpu() 하고, 원래 모양의 numpy 뷰
    (None 은 None)를 같은 순서로 돌려준다. 이어 붙이기·복사는 값을 바꾸지 않는다(종전 target.sample 의 표본 묶음과 같은 방식).
    dtype 이 섞이면 승격하지 않고 dtype 별로 따로 옮긴다(값 그대로 보존)."""
    out = [None] * len(tensors)
    by_dtype = {}
    for i, t in enumerate(tensors):
        if t is not None:
            by_dtype.setdefault(t.dtype, []).append(i)
    for idx in by_dtype.values():
        flat = torch.cat([tensors[i].detach().reshape(-1) for i in idx]).cpu().numpy()
        off = 0
        for i in idx:
            n = tensors[i].numel()
            out[i] = flat[off:off + n].reshape(tuple(tensors[i].shape))
            off += n
    return out


# 수정(2026-11-10): 학습 속도 — 헝가리안 정합 경로의 파이썬·발사 부담 제거용 도우미(값은 바꾸지 않는다).
#   [원인] 프로파일(results/diag_navsim_s1_div_20261109/verify_prof_b32)에서 정합 CPU 경로 약 300 ms/iter 동안 GPU 정지:
#   표본 32 × 층 6 × 과제 2 마다 to_device_async(pin_memory 1 회씩, 33 ms) · linear_sum_assignment 직렬 호출(64 ms) 등.
_STAGING = {}


def to_device_async_many(arrays, device):
    """# 수정(2026-11-10): numpy 정수 배열 여러 개를 고정 메모리 버퍼 하나에 이어 써서 H2D 복사 1 회로 보내고, 같은 순서의 장치 int64
    텐서(한 장치 버퍼의 1 차원 연속 조각 뷰)를 돌려준다. 각 조각의 값·dtype 은 to_device_async(a, device, torch.int64) 와 같다(복사만 함).
    고정 메모리 버퍼는 장치별로 몇 개(최대 4)를 두고 다시 쓴다: 실측 pin_memory() 는 약 0.4 MB 를 넘으면 호출마다 8~30 ms 가 걸렸다.
    직전 복사 뒤에 기록한 CUDA 이벤트가 끝난(query) 버퍼만 다시 쓰므로 진행 중인 복사를 덮어쓰지 않고, 그 때문에 호스트가 GPU 를
    기다리지도 않는다(끝난 버퍼가 없으면 새로 만든다; 4 개가 모두 쓰이는 중이면 가장 오래된 것을 기다린다)."""
    if len(arrays) == 0:
        return []
    arrays = [np.asarray(a).reshape(-1) for a in arrays]
    lens = [int(a.size) for a in arrays]
    total = sum(lens)
    device = torch.device(device)
    if device.type != "cuda":
        flat = np.concatenate(arrays).astype(np.int64, copy=False) if total > 0 else np.zeros(0, np.int64)
        dev = to_device_async(flat, device, torch.int64)
    else:
        pool = _STAGING.setdefault((device.type, device.index), [])
        slot = next((e for e in pool if e[1] is None or e[1].query()), None)
        if slot is None:
            if len(pool) < 4:
                slot = [None, None]; pool.append(slot)
            else:
                slot = pool.pop(0); pool.append(slot); slot[1].synchronize()
        if slot[0] is None or slot[0].numel() < total:
            slot[0] = torch.empty(max(1 << max(total - 1, 1).bit_length(), 1 << 16), dtype=torch.int64).pin_memory()
        buf = slot[0]
        host = buf.numpy()
        off = 0
        for a, n in zip(arrays, lens):
            host[off:off + n] = a; off += n
        dev = torch.empty(total, dtype=torch.int64, device=device)
        dev.copy_(buf[:total], non_blocking=True)
        slot[1] = torch.cuda.Event()
        slot[1].record(torch.cuda.current_stream(device))
    out, off = [], 0
    for n in lens:
        out.append(dev[off:off + n]); off += n
    return out


_LSA_POOL = None


def lsa_many(mats):
    """# 수정(2026-11-10): scipy linear_sum_assignment 를 여러 비용 행렬에 대해 스레드 풀로 실행한다(None 은 None).
    scipy 1.15 의 _lsap 는 계산 중 GIL 을 놓아 스레드가 실제로 병렬 실행된다(측정: _batched_assign 전체 1 스레드 100 ms → 4 스레드 54 → 8 스레드 41 → 16 스레드 39 ms).
    각 호출은 같은 행렬에 대한 같은 결정적 함수라 결과(행·열 인덱스)는 직렬 호출과 같다. 결과 순서는 입력 순서.
    스레드 수: 환경변수 HIPAD_LSA_THREADS(기본 8, 1 이하이면 직렬)."""
    import os
    from scipy.optimize import linear_sum_assignment
    global _LSA_POOL
    n_thr = int(os.environ.get("HIPAD_LSA_THREADS", "8"))
    work = [i for i, m in enumerate(mats) if m is not None]
    out = [None] * len(mats)
    if n_thr <= 1 or len(work) < 2:
        for i in work:
            out[i] = linear_sum_assignment(mats[i])
        return out
    if _LSA_POOL is None or _LSA_POOL._max_workers != n_thr:
        from concurrent.futures import ThreadPoolExecutor
        _LSA_POOL = ThreadPoolExecutor(max_workers=n_thr, thread_name_prefix="hipad_lsa")
    for i, r in zip(work, _LSA_POOL.map(linear_sum_assignment, [mats[i] for i in work])):
        out[i] = r
    return out


def pack_index(lens, device):
    """# 수정(2026-11-10): 표본별 개수 lens 로 이어 붙인 행(GT)의 보조 인덱스를 H2D 1 회로 만든다.
    반환 dict(lens, offs(numpy, 길이 bs+1), sid=행별 표본 번호, row_off=행이 속한 표본의 시작 행, row_len=그 표본의 행 수) — 장치 int64."""
    lens = [int(n) for n in lens]
    offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    sid = np.repeat(np.arange(len(lens), dtype=np.int64), lens)
    sid_d, off_d, len_d = to_device_async_many([sid, offs[:-1][sid], np.asarray(lens, np.int64)[sid]], device)
    return dict(lens=lens, offs=offs, sid=sid_d, row_off=off_d, row_len=len_d, _blk={})


def block_transpose(x, pk):
    """# 수정(2026-11-10): x (N, Q) — 표본 i 의 행 offs[i]:offs[i+1] — 를 표본마다 전치해 이어 붙인 1 차원 텐서로 재배치한다:
    out[offs[i]*Q : offs[i+1]*Q].view(Q, G_i) == x[offs[i]:offs[i+1]].T. 값은 고르기(복사)만 하므로 비트 그대로다.
    호스트에서 표본별 (Q, G_i) C 연속 행렬을 복사 없이 바로 꺼내려고 쓴다(종전 표본별 비용 행렬과 같은 모양·순서).
    인덱스는 (pk, Q) 별로 한 번 만들어 층 간 재사용한다."""
    n, q = x.shape
    src = pk["_blk"].get(q)
    if src is None:
        j = torch.arange(n, dtype=torch.int64, device=x.device)
        dst = (pk["row_off"] * q + (j - pk["row_off"]))[:, None] \
            + torch.arange(q, dtype=torch.int64, device=x.device)[None, :] * pk["row_len"][:, None]
        src = torch.empty(n * q, dtype=torch.int64, device=x.device)
        src[dst.reshape(-1)] = torch.arange(n * q, dtype=torch.int64, device=x.device)
        pk["_blk"][q] = src
    return x.reshape(-1)[src]
