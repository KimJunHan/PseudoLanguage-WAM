# 수정(2026-11-13): NAVSIM 평가 추론 가속 후보(미적용) — 같은 GPU 에 tools/test.py 를 K 개 띄워 장면 경계에서 자른 연속 구간을
#   하나씩 맡긴다. tools/test.py 를 고치지 않고 모듈로 불러 build_dataset 만 감싼다(구간 자르기). 나머지(config 병합·custom_imports·
#   cudnn_benchmark·set_random_seed·DataLoader·모델·single_gpu_test·mmcv.dump·evaluate)는 tools/test.py 그대로다.
#
#   결과 불변 근거(2026-11-13 확인):
#     - 시간 상태는 SparseDetector._maybe_reset_banks 가 scene_token 이 바뀔 때 4 개 뱅크를 reset() 한다(InstanceBank.reset 이
#       instance_id·prev_id 까지 0 으로). 개방루프 bank_length=1(run_step % 1 = 0), 스트림 그룹은 학습 전용.
#     - 추론 잡음(MapAlignedPlanTruncatedDiffusion)은 고정 시드 생성기 캐시 → 전역 난수 상태·처리 순서와 무관.
#     - 그러므로 "장면 경계(scene_token[i] != scene_token[i-1])에서만 자른 연속 구간"은 구간 첫 표본이 단일 실행에서도 뱅크 초기화 직후다.
#       구간 안의 순서·경계는 원래와 같다. 구간을 원래 순서로 이어 붙이면 단일 실행과 같은 출력 목록이 된다.
#
#   사용:
#     python tools/navsim/shard_eval/shard_test.py --num-shards K --shard-index k [--limit-samples N] [--meta-out m.json] \
#         -- <tools/test.py 인자 그대로: config ckpt --out shard_k.pkl --cfg-options ...>
#     K>1 이면 --eval/--format-only 금지(평가는 이어 붙인 뒤 한 번: --num-shards 1 -- ... --result_file merged.pkl --eval bbox).
#     --limit-samples N: 앞 N 표본(장면 경계로 내림)만 쓴다 — 검증 전용. 이때 metadata eval_tokens 도 그 구간 평가 프레임으로 줄인다.
#     --expect-tokens-sha: 최종 평가 단계에서 데이터셋 표본 token 목록이 구간 실행 때와 같은지 확인.
import argparse
import hashlib
import importlib.util
import json
import os
import os.path as osp
import sys
import time

import numpy as np

ROOT = osp.abspath(osp.join(osp.dirname(__file__), "..", "..", ".."))
TEST_PY = osp.join(ROOT, "tools", "test.py")


def tokens_sha(infos):
    h = hashlib.sha256()
    for i in infos:
        h.update(f"{i['scene_token']}\t{i['token']}\n".encode())
    return h.hexdigest()


def scene_starts(infos):
    """장면 경계 색인(= _maybe_reset_banks 가 뱅크를 비우는 표본). 0 포함."""
    st = [i["scene_token"] for i in infos]
    return [0] + [i for i in range(1, len(st)) if st[i] != st[i - 1]]


def shard_ranges(infos, k):
    """[0, N) 을 장면 경계에서만 잘라 표본 수가 비슷한 연속 구간 k 개로 나눈다(결정적)."""
    n = len(infos)
    starts = np.asarray(scene_starts(infos))
    if k > len(starts):
        raise ValueError(f"구간 수 {k} > 장면 구간 수 {len(starts)}")
    cuts, prev = [0], 0  # prev = 직전 자른 장면의 starts 색인
    for j in range(1, k):
        target = n * j / k
        lo, hi = prev + 1, len(starts) - (k - j)  # 빈 구간이 생기지 않는 후보 범위
        cand = starts[lo:hi + 1]
        p = lo + int(np.argmin(np.abs(cand - target)))  # 목표에 가장 가까운 장면 경계(동률이면 앞쪽)
        cuts.append(int(starts[p]))
        prev = p
    cuts.append(n)
    rngs = [(cuts[j], cuts[j + 1]) for j in range(k)]
    assert all(a < b for a, b in rngs) and rngs[0][0] == 0 and rngs[-1][1] == n
    return rngs


def main():
    if "--" not in sys.argv:
        raise SystemExit("사용: shard_test.py [옵션] -- <tools/test.py 인자>")
    sep = sys.argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--limit-samples", type=int, default=None)
    ap.add_argument("--meta-out", default=None, help="구간 정보 json(병합 단계가 검사)")
    ap.add_argument("--expect-tokens-sha", default=None)
    a = ap.parse_args(sys.argv[1:sep])
    test_argv = sys.argv[sep + 1:]
    if not 0 <= a.shard_index < a.num_shards:
        raise SystemExit(f"shard-index {a.shard_index} 범위 밖(K={a.num_shards})")
    if a.num_shards > 1 and any(x in test_argv for x in ("--eval", "--format-only", "--result_file")):
        raise SystemExit("구간 실행(K>1)에서는 --eval/--format-only/--result_file 금지 — 평가는 병합 뒤 한 번만")

    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    sys.path.insert(0, osp.dirname(TEST_PY))  # python tools/test.py 와 같은 sys.path[0]
    spec = importlib.util.spec_from_file_location("hipad_tools_test", TEST_PY)
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)

    info = {}
    orig_build = T.build_dataset

    def build_dataset_shard(cfg, *args, **kw):
        ds = orig_build(cfg, *args, **kw)
        n0 = len(ds.data_infos)
        # 표본 색인과 길이가 같은 다른 속성이 있으면 같이 잘라야 한다 — 아는 것(flag)만 자르고 모르는 것은 멈춘다.
        for k_, v in vars(ds).items():
            if k_ in ("data_infos", "flag"):
                continue
            if isinstance(v, (list, tuple, np.ndarray)) and len(v) == n0:
                raise RuntimeError(f"데이터셋 속성 {k_} 의 길이가 표본 수 {n0} 와 같다 — 자르는 규칙을 먼저 정할 것")
        infos = ds.data_infos
        lo_hi_limit = (0, n0)
        if a.limit_samples is not None:
            st = [s for s in scene_starts(infos) if s <= a.limit_samples] + ([n0] if a.limit_samples >= n0 else [])
            end = n0 if a.limit_samples >= n0 else st[-1]
            if end <= 0:
                raise RuntimeError(f"--limit-samples {a.limit_samples} 가 첫 장면보다 작다")
            lo_hi_limit = (0, end)
            infos = infos[:end]
        full_sha = tokens_sha(infos)
        rngs = shard_ranges(infos, a.num_shards)
        lo, hi = rngs[a.shard_index]
        sub = infos[lo:hi]
        if a.limit_samples is not None and "eval_tokens" in (ds.metadata or {}):
            keep = {i["navsim_token"] for i in infos if i.get("is_eval_frame")}
            ds.metadata = dict(ds.metadata)
            ds.metadata["eval_tokens"] = [t for t in ds.metadata["eval_tokens"] if t in keep]
        ds.data_infos = sub
        if hasattr(ds, "flag"):
            ds.flag = np.asarray(ds.flag)[lo_hi_limit[0]:lo_hi_limit[1]][lo:hi]
        if a.expect_tokens_sha is not None and a.expect_tokens_sha != full_sha:
            raise RuntimeError(f"표본 token 목록 sha {full_sha} != 기대값 {a.expect_tokens_sha} (구간 실행과 데이터셋이 다르다)")
        info.update(num_shards=a.num_shards, shard_index=a.shard_index, start=lo, end=hi, total=len(infos),
                    total_unlimited=n0, limit_samples=a.limit_samples, tokens_sha=full_sha,
                    shard_tokens_sha=tokens_sha(sub), num_scenes=len(scene_starts(sub)), ranges=rngs)
        print(f"[shard_test] 구간 {a.shard_index}/{a.num_shards}: 표본 [{lo}, {hi}) / {len(infos)} "
              f"(장면 {info['num_scenes']}), token sha {full_sha[:12]}", flush=True)
        return ds

    T.build_dataset = build_dataset_shard

    orig_sgt = T.single_gpu_test

    def single_gpu_test_timed(model, data_loader, *args, **kw):
        t0 = time.time()
        out = orig_sgt(model, data_loader, *args, **kw)
        dt = time.time() - t0
        if len(out) != info["end"] - info["start"]:
            raise RuntimeError(f"출력 {len(out)} != 구간 표본 {info['end'] - info['start']}")
        info.update(n_outputs=len(out), infer_sec=dt, samples_per_sec=len(out) / dt if dt > 0 else None)
        print(f"\n[shard_test] 추론 {len(out)} 표본 {dt:.1f} s ({len(out) / max(dt, 1e-9):.2f} 표본/s)", flush=True)
        return out

    T.single_gpu_test = single_gpu_test_timed

    sys.argv = [TEST_PY] + test_argv
    import torch
    torch.multiprocessing.set_start_method("fork")  # tools/test.py __main__ 와 같다
    t0 = time.time()
    T.main()
    info["wall_sec"] = time.time() - t0
    info["test_argv"] = test_argv
    info["env_HIPAD_DAF_DETERMINISTIC"] = os.environ.get("HIPAD_DAF_DETERMINISTIC")
    if a.meta_out:
        with open(a.meta_out + ".tmp", "w") as f:
            json.dump(info, f, indent=1)
        os.replace(a.meta_out + ".tmp", a.meta_out)


if __name__ == "__main__":
    main()
