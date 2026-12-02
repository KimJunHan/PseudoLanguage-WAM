# 수정(2026-11-13): NAVSIM 구간 병렬 평가 후보 검증용 — 두 pkl(results.pkl·navsim_pred.pkl 등)을 바이트(sha256)와 내용(깊은 비교:
#   dict 키·순서, list 길이, numpy 는 dtype·shape·np.array_equal(NaN 위치 포함), torch 텐서는 dtype·device·stride + cpu numpy 같은 비교)
#   과 표준형 sha256(텐서·배열 → dtype·device·shape·stride·원시 바이트)으로 비교한다.
#   주의: results.pkl 은 torch 텐서를 담아 파일 바이트가 실행마다 다르다 — torch 레거시 storage 직렬화가 storage 메모리 주소
#   (_cdata)를 키로 적는다(같은 값의 clone 도 바이트가 다름, 2026-11-13 확인). 그래서 results.pkl 은 내용·표준형 sha 로 판정한다.
#   사용: python tools/navsim/shard_eval/compare_outputs.py A.pkl B.pkl [A2.pkl B2.pkl ...]   (모두 같으면 rc 0)
#   읽는 pkl 은 이 저장소 평가가 만든 파일뿐이다(외부 파일 아님).
import hashlib
import pickle
import sys

import numpy as np


def _arr(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy(), f"{x.dtype}|{x.device}|stride{tuple(x.stride())}"
    except ImportError:
        pass
    return x, None


def diff(a, b, path="", out=None, limit=20):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    a, ta = _arr(a)
    b, tb = _arr(b)
    if ta != tb:
        out.append(f"{path}: torch dtype|device|stride {ta} != {tb}")
    elif type(a) is not type(b):
        out.append(f"{path}: 형 {type(a).__name__} != {type(b).__name__}")
    elif isinstance(a, dict):
        if list(a.keys()) != list(b.keys()):
            out.append(f"{path}: 키(순서 포함) 다름 {list(a.keys())[:5]} / {list(b.keys())[:5]}")
        else:
            for k in a:
                diff(a[k], b[k], f"{path}[{k!r}]", out, limit)
    elif isinstance(a, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: 길이 {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff(x, y, f"{path}[{i}]", out, limit)
    elif isinstance(a, np.ndarray):
        if a.dtype != b.dtype or a.shape != b.shape:
            out.append(f"{path}: dtype/shape {a.dtype}{a.shape} != {b.dtype}{b.shape}")
        elif not np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"):
            d = np.abs(a.astype(np.float64) - b.astype(np.float64)) if a.dtype.kind in "fciu" else None
            out.append(f"{path}: 값 다름" + (f" (최대 차 {np.nanmax(d):.3g}, 다른 원소 {int((a != b).sum())})" if d is not None else ""))
    elif isinstance(a, (float, np.floating)):
        if not (a == b or (np.isnan(a) and np.isnan(b))):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def canon(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return ("T", str(x.dtype), str(x.device), tuple(x.shape), tuple(x.stride()), x.detach().cpu().contiguous().numpy().tobytes())
    except ImportError:
        pass
    if isinstance(x, np.ndarray):
        return ("N", x.dtype.str, x.shape, np.ascontiguousarray(x).tobytes())
    if isinstance(x, dict):
        return ("D", tuple((k, canon(v)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return (type(x).__name__, tuple(canon(v) for v in x))
    return ("V", type(x).__name__, repr(x))


def canon_sha(obj):
    h = hashlib.sha256()
    for item in (obj if isinstance(obj, list) else [obj]):
        h.update(pickle.dumps(canon(item), protocol=4))
    return h.hexdigest()


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    ps = sys.argv[1:]
    assert ps and len(ps) % 2 == 0, "A B 쌍으로 준다"
    ok = True
    for pa, pb in zip(ps[::2], ps[1::2]):
        A, B = pickle.load(open(pa, "rb")), pickle.load(open(pb, "rb"))
        d = diff(A, B)
        sa, sb = sha(pa), sha(pb)
        n = len(A) if hasattr(A, "__len__") else "-"
        ca, cb = canon_sha(A), canon_sha(B)
        print(f"{pa}\n  vs {pb}\n  항목 {n}, 내용 {'같음' if not d else '다름'}, 표준형 sha {'같음' if ca == cb else '다름'} "
              f"({ca[:16]} / {cb[:16]}), 파일 바이트 {'같음' if sa == sb else '다름'} (sha256 {sa[:16]} / {sb[:16]})")
        for x in d:
            print("   ", x)
        ok &= (not d) and ca == cb
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
