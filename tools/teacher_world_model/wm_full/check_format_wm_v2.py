# 수정(2026-11-26): 사용자 결정 "통합 형식" — 형식 점검(CPU). 새 파일.
"""통합 자료(data_v2) ↔ W v1 자료(data, 사전 시험과 같은 줄 규칙) 행 대 행 점검. 하나라도 0 이 아니면 종료 코드 1.
  key        : (token, cam) 순서 같음
  fields     : imgs·has_prev·K·s2l·n_obj·box_index 집합 같음
  objset     : 물체 집합(cls, b, c, d, v, a, w) 같음 — 순서만 다름
  gt_objset  : pcg_common(v1) objects_for_cam 의 물체 집합(cls, b, c, d)과 같음 (표본 일부, --gt_every)
  roundtrip  : parse → format 이 원문과 같음, 형식 오류 줄 0
  count      : n=K 의 K = 물체 줄 수 = n_obj
  order      : u 오름차순(같으면 깊이)
  prompt     : 프롬프트 = wm_v2_common.build_prompt(cam, has_prev, cond)
  gen_noans  : 생성 행(gen_*)에 answer·n_obj·box_index 없음
  wa         : train_<T>_WA 의 cond 가 plan 줄 또는 'unavailable' 줄, gen_<T>_WAdrop 의 cond = PLAN_DROPPED
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/teacher_world_model/wm_full"))
import wm_v2_common as V  # noqa: E402

W, P1 = V.W, V.P1


def key_obj(o, motion=True):
    k = (o["cls"], tuple(o["b"]), tuple(o["c"]), round(o["d"], 1))
    if motion:
        k += (None if o["v"] is None else tuple(round(float(x), 1) for x in o["v"]), o["a"], o["w"])
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", default="results/teacher_world_model_20261126/wm_full/data")
    ap.add_argument("--v2", default="results/teacher_world_model_20261126/wm_full/data_v2")
    ap.add_argument("--gt_every", type=int, default=20)
    a = ap.parse_args()
    # 로컬 산출물(이 저장소의 info pkl) — 외부 입력 아님
    infos = {i["token"]: i for f in ("data/infos/nuscenes_infos_train.pkl", "data/infos/nuscenes_infos_val.pkl")
             for i in pickle.load(open(ROOT / f, "rb"))["infos"]}
    out = {}
    for T in "AB":
        for nm in (f"train_{T}", f"hold_{T}", f"gen_{T}"):
            bad = dict(key=0, fields=0, objset=0, gt_objset=0, roundtrip=0, count=0, order=0, prompt=0, gen_noans=0)
            n = 0
            with open(ROOT / a.v1 / f"{nm}.jsonl") as f1, open(ROOT / a.v2 / f"{nm}.jsonl") as f2:
                for k, (l1, l2) in enumerate(zip(f1, f2)):
                    r1, r2 = json.loads(l1), json.loads(l2); n += 1
                    bad["key"] += (r1["token"], r1["cam"]) != (r2["token"], r2["cam"])
                    bad["fields"] += any(r1[x] != r2[x] for x in ("imgs", "has_prev", "K", "s2l_R", "s2l_t"))
                    bad["prompt"] += r2["prompt"] != V.build_prompt(r2["cam"], r2["has_prev"], r2["cond"])
                    if nm.startswith("gen_"):
                        bad["gen_noans"] += any(x in r2 for x in ("answer", "n_obj", "box_index"))
                        continue
                    bad["fields"] += (r1["n_obj"] != r2["n_obj"]) or sorted(r1["box_index"]) != sorted(r2["box_index"])
                    o1, e1 = W.parse_answer(r1["answer"]); o2, e2, nd = V.parse_answer(r2["answer"])
                    bad["objset"] += sorted(map(key_obj, o1)) != sorted(map(key_obj, o2))
                    sfx = [r2["answer"].split("\n")[i + 1][len(P1.format_answer([o])):] for i, o in enumerate(o2)]
                    bad["roundtrip"] += e2 != 0 or V.format_answer(o2, sfx) != r2["answer"]
                    bad["count"] += not (nd == len(o2) == r2["n_obj"])
                    bad["order"] += any((o2[i]["c"][0], o2[i]["d"]) < (o2[i - 1]["c"][0], o2[i - 1]["d"]) for i in range(1, len(o2)))
                    if k % a.gt_every == 0:
                        g = P1.objects_for_cam(infos[r2["token"]], r2["cam"])
                        bad["gt_objset"] += sorted(key_obj(dict(o, d=float(o["d"])), False) for o in g) != sorted(key_obj(o, False) for o in o2)
            assert sum(1 for _ in open(ROOT / a.v1 / f"{nm}.jsonl")) == n == sum(1 for _ in open(ROOT / a.v2 / f"{nm}.jsonl")), nm
            out[nm] = dict(n=n, **bad)
        # WA 변형
        badwa = 0; nwa = 0
        for nm, want in ((f"train_{T}_WA", None), (f"gen_{T}_WAdrop", W.PLAN_DROPPED)):
            p = ROOT / a.v2 / f"{nm}.jsonl"
            if not p.exists():
                continue
            for l in open(p):
                r = json.loads(l); nwa += 1
                ok = (r["cond"] == want) if want else (isinstance(r["cond"], str) and (r["cond"].startswith("Ego plan") or r["cond"] == W.PLAN_DROPPED))
                badwa += (not ok) or r["prompt"] != V.build_prompt(r["cam"], r["has_prev"], r["cond"])
        out[f"wa_{T}"] = dict(n=nwa, bad=badwa)
    fails = sum(v for d in out.values() for k, v in d.items() if k not in ("n",))
    out["PASS"] = fails == 0
    json.dump(out, open(ROOT / a.v2 / "check_format.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    sys.exit(0 if fails == 0 else 1)


if __name__ == "__main__":
    main()
