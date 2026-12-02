# 수정(2026-11-26): 사용자 지시 "DN 관문" — 새 파일. train 부분집합(장면 4 번째마다, tools/nusc_trainsub_eval.py 와 같은 정의)을
#   **학습에서 빼낸** train pkl(나머지 장면)을 만든다. 관문 학습은 이 pkl 로, 판정은 빼낸 부분집합에서 한다(val 미사용).
#   [왜] 11-25 보정에서 전체 train 으로 학습한 모델은 train 부분집합 검출 mAP·NDS 가 포화(.81)해 val 과 부호가 달랐다
#   (TODO.md 11-25 10:55). 부분집합을 학습에서 빼면 같은 train 분할 안에서 처음 보는 장면으로 판정할 수 있다.
#   사용: PYTHONPATH=. python tools/nusc_dn_gate_split.py  → results/nusc_trainsub/stride4/nuscenes_infos_train_excl_s4.pkl + excl_meta.json
import hashlib
import json
import os
import pickle
import sys

sys.path.insert(0, os.getcwd())
from tools.nusc_trainsub_eval import TRAIN_PKL, ensure_subset, subset_indices  # noqa: E402

STRIDE = 4


def main():
    sub_pkl, names = ensure_subset(STRIDE)
    d = os.path.dirname(sub_pkl)
    out = os.path.join(d, f"nuscenes_infos_train_excl_s{STRIDE}.pkl")
    mj = os.path.join(d, "excl_meta.json")
    data = pickle.load(open(TRAIN_PKL, "rb"))
    infos = data["infos"]
    idx = set(subset_indices(infos, STRIDE))
    sub_meta = json.load(open(os.path.join(d, "subset_meta.json")))
    if sorted(idx) != sub_meta["src_indices"]:
        raise SystemExit("부분집합 색인이 subset_meta.json 과 다르다 — 원본 pkl 변경 의심")
    rest = [x for i, x in enumerate(infos) if i not in idx]
    sub_scenes = {infos[i]["scene_token"] for i in idx}
    rest_scenes = {x["scene_token"] for x in rest}
    if sub_scenes & rest_scenes:
        raise SystemExit("장면이 부분집합과 나머지에 동시에 있다")
    if len(rest) + len(idx) != len(infos):
        raise SystemExit("표본 수 불일치")
    st = os.stat(TRAIN_PKL)
    src = dict(path=os.path.realpath(TRAIN_PKL), size=st.st_size, mtime=int(st.st_mtime))
    if os.path.exists(out) and os.path.exists(mj):
        m = json.load(open(mj))
        if m["source"] != src:
            raise SystemExit(f"{out} 은 다른 원본으로 만든 것 — 원인 확인")
        print(f"[excl] 이미 있음 {out}: 표본 {m['n_samples']} 장면 {m['n_scenes']}")
        return
    tmp = out + ".tmp"
    pickle.dump(dict(infos=rest, metadata=data["metadata"]), open(tmp, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out)
    h = hashlib.sha256("\n".join(x["token"] for x in rest).encode()).hexdigest()
    json.dump(dict(source=src, stride=STRIDE, n_samples=len(rest), n_scenes=len(rest_scenes), token_sha256=h,
                   heldout_pkl=sub_pkl, heldout_samples=len(idx), heldout_scenes=len(sub_scenes)), open(mj, "w"))
    print(f"[excl] {out}: 표본 {len(rest)} 장면 {len(rest_scenes)} (빼낸 부분집합 {len(idx)} 표본 {len(sub_scenes)} 장면)")


if __name__ == "__main__":
    main()
