# 신규(2026-12-03, 진단 "2번"): fpred.py(F0 체인이 실행 중 — 수정 금지)를 그대로 import 해 오라클 렌더 갈래(OR1..OR5)로 학습·보류 평가.
#   망·HP·정규화·쌍·평가 함수 모두 fpred 와 같고, 렌더 파일 이름만 다르다(<split>_render_<variant>.npy). 진단이며 관문이 아니다.
"""사용: CUDA_VISIBLE_DEVICES=<g> python tools/c2_temporal/fpred_oracle.py <feat_dir> <variant> <seed> <out_dir>"""
import json, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fpred as FP  # noqa: E402


def main():
    fd, var, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    assert var in ("OR1", "OR2", "OR3", "OR4", "OR5"), var
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    assert cvd in ("0", "2", "3") and (cvd != "0" or os.environ.get("HIPAD_ALLOW_GPU0") == "1"), "GPU 0(HIPAD_ALLOW_GPU0=1)/2/3 만, GPU1 금지"
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    a = type("A", (), dict(feat_dir=fd, arm=var, seed=seed, out=out, steps=FP.HP["steps"]))()
    od = os.path.join(out, f"{var}_s{seed}"); os.makedirs(od, exist_ok=True)
    net, st, log, sec = FP.train(a, "cuda")
    torch.save(net.state_dict(), os.path.join(od, "net.pt"))
    res, scene, pairs = FP.evaluate(a, net, st, "cuda")
    np.savez(os.path.join(od, "held_err.npz"), scene=scene, pairs=pairs, **res)
    info = dict(arm=var, seed=seed, steps=a.steps, hp=FP.HP, train_seconds=round(sec, 1), log=log, diagnostic=True,
                peak_mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), **{f"held_{k}": float(np.nanmean(v)) for k, v in res.items()})
    json.dump(info, open(os.path.join(od, "info.json"), "w"), indent=1)
    print(f"[완료] {var} s{seed} 보류 전체 {info['held_all']:.4f} 물체 {info['held_obj']:.4f} 지도 {info['held_map']:.4f}")


if __name__ == "__main__":
    main()
