# 수정(2026-12-03): 새 파일 — 전체 val 두 결과(장면 경계 초기화 없음 = 배포 / 있음)의 표본별 계획 차를 장면 안 프레임 번호와
#   경계 종류(직전 장면과 |dt|<=2 s = 같은 로그 연속 / >2 s = 무관 장면)별로 모은다. 지표 자체는 eval_nusc_planning.py 결과를 쓴다.
import json
import pickle
import sys

import numpy as np


def main():
    a, b, out = sys.argv[1], sys.argv[2], sys.argv[3]
    # pickle: 저장소 자체 평가 산출물·nuScenes infos(외부 입력 아님)
    A = pickle.load(open(a, "rb"))
    B = pickle.load(open(b, "rb"))
    inf = pickle.load(open("data/infos/nuscenes_infos_val.pkl", "rb"))
    inf = inf["infos"] if isinstance(inf, dict) else inf
    assert len(A) == len(B) == len(inf)
    sc = [x["scene_token"] for x in inf]
    ts = np.array([x["timestamp"] for x in inf]) / 1e6
    frame, kind = np.zeros(len(inf), int), np.empty(len(inf), object)
    for i in range(len(inf)):
        if i == 0:
            frame[i], kind[i] = 0, "first"
        elif sc[i] != sc[i - 1]:
            frame[i] = 0
            kind[i] = "cont" if abs(ts[i] - ts[i - 1]) <= 2 else "stale"
        else:
            frame[i], kind[i] = frame[i - 1] + 1, kind[i - 1]
    d = np.array([np.abs(A[i]["img_bbox"]["plan_temp_2hz"].numpy() - B[i]["img_bbox"]["plan_temp_2hz"].numpy()).max()
                  for i in range(len(inf))])
    res = {}
    for k in ("first", "cont", "stale"):
        m = kind == k
        rows = {}
        for lo, hi, name in ((0, 1, "f0"), (1, 4, "f1-3"), (4, 12, "f4-11"), (12, 99, "f12+")):
            mm = m & (frame >= lo) & (frame < hi)
            if mm.sum():
                rows[name] = dict(n=int(mm.sum()), mean=float(d[mm].mean()), p90=float(np.percentile(d[mm], 90)),
                                  max=float(d[mm].max()), frac_gt_1cm=float((d[mm] > 0.01).mean()))
        res[k] = dict(n_scenes=int((m & (frame == 0)).sum()), **rows)
    res["all"] = dict(n=len(d), mean=float(d.mean()), frac_gt_1cm=float((d > 0.01).mean()), frac_gt_0_5m=float((d > 0.5).mean()))
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
