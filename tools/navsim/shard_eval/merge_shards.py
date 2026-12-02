# 수정(2026-11-13): NAVSIM 평가 추론 가속 후보(미적용) — shard_test.py 구간 출력(outputs_<k>.pkl + meta_<k>.json)을 원래 표본 순서로
#   이어 붙여 tools/test.py 가 single_gpu_test 뒤에 갖는 것과 같은 출력 목록(list)을 만든다. 평가(results.pkl·navsim_pred.pkl)는
#   이 파일을 tools/test.py --result_file 로 넘겨 원래 경로(mmcv.dump → dataset.evaluate) 그대로 한다(shard_test.py --num-shards 1).
#   검사(대체·건너뛰기 없음): 구간 수·순서·연속성([0,N) 빈틈·겹침 없음)·표본 token 목록 sha·config/체크포인트/추가 인자 일치·출력 수.
#   사용: python tools/navsim/shard_eval/merge_shards.py --shard-dir D --num-shards K --out D/merged_outputs.pkl
#   표준출력 마지막 줄 = 전체 token sha(최종 평가의 --expect-tokens-sha 로 넘긴다).
import argparse
import json
import os
import os.path as osp
import pickle  # 이 스크립트가 읽는 pkl 은 같은 실행의 shard_test.py(tools/test.py mmcv.dump) 산출물뿐이다(외부 파일 아님)


def _norm_argv(v):
    v = list(v)
    v[v.index("--out") + 1] = "<OUT>"  # 구간마다 다른 것은 --out 값뿐이어야 한다
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    metas = [json.load(open(osp.join(a.shard_dir, f"meta_{k}.json"))) for k in range(a.num_shards)]
    m0 = metas[0]
    pos = 0
    for k, m in enumerate(metas):
        if m["num_shards"] != a.num_shards or m["shard_index"] != k:
            raise RuntimeError(f"meta_{k}: num_shards/shard_index 불일치 {m['num_shards']}/{m['shard_index']}")
        for key in ("tokens_sha", "total", "limit_samples", "ranges", "env_HIPAD_DAF_DETERMINISTIC"):
            if m[key] != m0[key]:
                raise RuntimeError(f"meta_{k}: {key} 가 구간 0 과 다르다({m[key]} != {m0[key]})")
        # config·체크포인트·추가 인자(--out 값만 다름)가 같아야 한다
        if _norm_argv(m["test_argv"]) != _norm_argv(m0["test_argv"]):
            raise RuntimeError(f"meta_{k}: tools/test.py 인자가 구간 0 과 다르다\n{m['test_argv']}\n{m0['test_argv']}")
        if m["start"] != pos:
            raise RuntimeError(f"meta_{k}: 시작 {m['start']} != 기대 {pos} (빈틈/겹침)")
        if m["n_outputs"] != m["end"] - m["start"]:
            raise RuntimeError(f"meta_{k}: 출력 {m['n_outputs']} != 구간 길이 {m['end'] - m['start']}")
        pos = m["end"]
    if pos != m0["total"]:
        raise RuntimeError(f"구간 끝 {pos} != 전체 표본 {m0['total']}")

    merged = []
    for k, m in enumerate(metas):
        out_path = m["test_argv"][m["test_argv"].index("--out") + 1]
        with open(out_path, "rb") as f:
            part = pickle.load(f)
        if len(part) != m["n_outputs"]:
            raise RuntimeError(f"{out_path}: 길이 {len(part)} != meta {m['n_outputs']}")
        merged.extend(part)
    with open(a.out + ".tmp", "wb") as f:
        pickle.dump(merged, f)  # mmcv.load(.pkl) 로 읽힌다(tools/test.py --result_file)
    os.replace(a.out + ".tmp", a.out)
    print(f"[merge_shards] {a.num_shards} 구간 → {len(merged)} 표본 → {a.out}")
    print(m0["tokens_sha"])


if __name__ == "__main__":
    main()
