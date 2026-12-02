# 수정(2026-11-17): 새 파일 — 시간 뱅크 장면 경계 초기화 진단(평가 전용). tools/test.py(무수정)를 그대로 불러 돌리되,
#   SparseDetector._maybe_reset_banks 를 인스턴스 단위로 감싸 (a) scene_token 이 바뀐 횟수, (b) 실제 초기화 횟수와 초기화 직후
#   det/ego/plan 뱅크가 비었는지, (c) 경계에서 직전 프레임과의 시간차(|dt|<=max_time_interval 이면 초기화 없을 때 낡은 뱅크가
#   update 의 시간 마스크를 통과)를 센다. 모델·config·데이터 경로는 바꾸지 않는다. 결과: $BANKRESET_COUNT_JSON.
#   사용: PYTHONPATH=. python tools/diag/bankreset_20261117/test_bankreset.py <tools/test.py 와 같은 인자>
import atexit
import importlib.util
import json
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO)
_spec = importlib.util.spec_from_file_location("hipad_tools_test", os.path.join(REPO, "tools", "test.py"))
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

OUT_JSON = os.environ.get("BANKRESET_COUNT_JSON")
STATS = dict(frames=0, scene_changes=0, resets=0, reset_banks_empty=0, reset_banks_not_empty=0,
             boundary_abs_dt_le_2s=0, boundary_abs_dt_gt_2s=0, boundary_dt_hist={}, reset_enabled=None,
             boundary_frames_head=[])
_BANKS = ("det_instance_bank", "map_instance_bank", "ego_instance_bank", "plan_instance_bank")


def _metas(data):
    m = data.get("img_metas")
    if isinstance(m, list) and m and isinstance(m[0], (list, tuple)):
        m = m[0]
    return m


def _banks_empty(det):
    dec = det.head.onedecoder_head
    for name in _BANKS:
        for b in list(getattr(dec, name + "_list", []) or []) + [getattr(dec, name, None)]:
            if b is not None and getattr(b, "cached_feature", None) is not None:
                return False
    return True


def _patch(det):
    orig = det._maybe_reset_banks
    st = {"tok": None, "ts": None}
    STATS["reset_enabled"] = bool(det.reset_bank_on_scene_change)

    def wrapped(data):
        m = _metas(data)
        tok = m[0]["scene_token"]
        ts = float(m[0]["timestamp"])
        i = STATS["frames"]
        STATS["frames"] += 1
        if tok != st["tok"]:
            STATS["scene_changes"] += 1
            if st["ts"] is not None:
                dt = ts - st["ts"]
                k = "le2" if abs(dt) <= 2.0 else "gt2"
                STATS["boundary_abs_dt_le_2s" if k == "le2" else "boundary_abs_dt_gt_2s"] += 1
                key = f"{round(dt, 1)}" if abs(dt) <= 5 else ("<-5" if dt < 0 else ">5")
                STATS["boundary_dt_hist"][key] = STATS["boundary_dt_hist"].get(key, 0) + 1
            if len(STATS["boundary_frames_head"]) < 50:
                STATS["boundary_frames_head"].append(i)
        before = det._last_scene_token
        orig(data)
        if det.reset_bank_on_scene_change and det._last_scene_token != before:
            STATS["resets"] += 1
            if _banks_empty(det):
                STATS["reset_banks_empty"] += 1
            else:
                STATS["reset_banks_not_empty"] += 1
        st["tok"], st["ts"] = tok, ts

    det._maybe_reset_banks = wrapped


_orig_sgt = T.single_gpu_test


def single_gpu_test(model, *a, **k):
    det = model.module if hasattr(model, "module") else model
    _patch(det)
    print(f"[bankreset] reset_bank_on_scene_change={det.reset_bank_on_scene_change} "
          f"HIPAD_DAF_DETERMINISTIC={os.environ.get('HIPAD_DAF_DETERMINISTIC')} cudnn.benchmark={torch.backends.cudnn.benchmark}",
          flush=True)
    out = _orig_sgt(model, *a, **k)
    _dump()
    print(f"[bankreset] {json.dumps({k2: v for k2, v in STATS.items() if k2 != 'boundary_frames_head'})}", flush=True)
    return out


def _dump():
    if OUT_JSON:
        with open(OUT_JSON, "w") as f:
            json.dump(STATS, f, indent=1)


T.single_gpu_test = single_gpu_test
atexit.register(_dump)

if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    T.main()
