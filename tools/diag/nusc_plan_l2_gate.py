# 수정(2026-12-01): 사용자 승인 "고칠 후보 A 진행" — 새 파일. docs/nusc_plan_l2_regression_diag_20261201.md §4 A 의 사전 등록 관문.
"""2단계 EMA train 전수 plan_scorer 덤프(dump_plan_feats.py --split train)에서 원시 argmax 모드의 L2(평가기와 같은 누적 평균 1s/2s/3s/avg)를 낸다.
미래 GT 가 완비된 표본만(gt_mask 전부 1, 평가기 규칙). 속력 구간(CAN ||ego_status[6:8]||, 경계 0.5/3/6/9 m/s)별 값도 낸다.
관문(학습 시작 전에 고정): 원시 avg ≤ --thresh(기본 0.465) 이면 PASS(H2 확정), 아니면 FAIL. 출력 JSON 에 판정을 기록하고 FAIL 이면 종료 코드 2.
선형대수는 쓰지 않는다(원소 연산만 — 이 환경 numpy linalg 오류 회피와 무관하게 결과 동일).
사용: python tools/diag/nusc_plan_l2_gate.py <dump_train 폴더> --info data/infos/nuscenes_infos_train.pkl --out <json> [--thresh 0.465]
"""
import argparse, glob, json, os, pickle, sys
import numpy as np


def cum(v):
    m = v.mean(0); c = [float(m[:j + 1].mean()) for j in range(6)]
    return dict(**{"1s": c[1], "2s": c[3], "3s": c[5]}, avg=(c[1] + c[3] + c[5]) / 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump"); ap.add_argument("--info", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--thresh", type=float, default=0.465)
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.dump, "manifest.json")))
    fs = sorted(glob.glob(os.path.join(a.dump, "shard_*.npz")))
    if len(fs) != len(man["shards"]):
        raise SystemExit(f"샤드 {len(fs)} != manifest {len(man['shards'])} — 덤프 미완")
    Z = {k: [] for k in ("idx", "modes", "raw_logits", "gt_traj", "gt_mask")}
    for f in fs:
        z = np.load(f)
        for k in Z: Z[k].append(z[k])
    Z = {k: np.concatenate(v) for k, v in Z.items()}
    if len(Z["idx"]) != man["num_samples"]:
        raise SystemExit(f"표본 {len(Z['idx'])} != {man['num_samples']}")
    ok = (Z["gt_mask"] == 1).all(1); Z = {k: v[ok] for k, v in Z.items()}
    ar = np.arange(len(Z["idx"]))
    l2m = np.sqrt(((Z["modes"] - Z["gt_traj"][:, None]) ** 2).sum(-1))
    raw = l2m[ar, Z["raw_logits"].argmax(1)]
    orc = l2m[ar, l2m.mean(-1).argmin(1)]
    infos = pickle.load(open(a.info, "rb")); infos = infos["infos"] if isinstance(infos, dict) else infos
    spd = np.array([np.linalg.norm(np.asarray(infos[i]["ego_status"])[6:8]) for i in Z["idx"]])
    edges = [0, 0.5, 3, 6, 9, 99]
    out = dict(dump=a.dump, checkpoint=man["checkpoint"]["path"], n=int(len(ar)), raw=cum(raw), oracle_avg=cum(orc),
               by_speed={f"{edges[i]}-{edges[i + 1]}": dict(n=int(((spd >= edges[i]) & (spd < edges[i + 1])).sum()),
                                                            raw=cum(raw[(spd >= edges[i]) & (spd < edges[i + 1])]))
                         for i in range(5)},
               thresh=a.thresh, rule="원시 argmax L2 avg ≤ thresh → PASS(H2: 2단계 DDP2·G=3 판이 원인)",
               ref=dict(dnfinal_ddp2_g3=0.4974, lang_final_g6=0.4559))
    out["verdict"] = "PASS" if out["raw"]["avg"] <= a.thresh else "FAIL"
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(dict(raw=out["raw"], oracle=out["oracle_avg"], verdict=out["verdict"], n=out["n"]), ensure_ascii=False))
    sys.exit(0 if out["verdict"] == "PASS" else 2)


if __name__ == "__main__":
    main()
