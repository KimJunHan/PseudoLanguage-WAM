# 수정(2026-12-04): 진단 전용 새 파일(CPU, 읽기만) — B2D Track(지난 1 s 변위) vs 시뮬레이터 속도 차이 원인. 결과: 10 Hz 확인(1 프레임 변위×10 ≈ v, 비 0.996),
#   world2lidar 변환 = npc2world 세계 변위(차 0.001 m), 1 s 변위 = 11 프레임 평균 속력(차 0.031 m/s) → 차이는 가감속(|v_t − v_{t−1}| 중앙 1.17 m/s), 버그 아님.
# B2D Track(1 s 변위) vs 시뮬레이터 속도 차이 원인 진단(읽기 전용)
import pickle, collections, numpy as np
d = pickle.load(open('data/infos/b2d_infos_val.pkl', 'rb'))   # 프로젝트 자체 생성 infos
by = collections.defaultdict(dict)
for inf in d:
    by[inf['folder']][int(inf['frame_idx'])] = inf
gaps = collections.Counter()
for f, fr in by.items():
    ks = sorted(fr); gaps.update(np.diff(ks).tolist())
print('frame_idx 간격 분포', gaps.most_common(5))
def wpos(inf, j):
    return np.asarray(inf['npc2world'][j])[:3, 3]
R = collections.defaultdict(list)
for f, fr in by.items():
    for t in sorted(fr):
        if t % 5 or not all((t - k) in fr for k in range(11)):
            continue
        cur = fr[t]; past = fr[t - 10]
        W = np.asarray(cur['sensors']['LIDAR_TOP']['world2lidar']); Wp = np.asarray(past['sensors']['LIDAR_TOP']['world2lidar'])
        ids = list(cur['gt_ids'])
        for j, i in enumerate(ids):
            v = np.hypot(*cur['gt_boxes'][j, 7:9])
            if v < 0.5:
                continue
            chain = []
            ok = True
            for k in range(10, -1, -1):
                fk = fr[t - k]; m = np.nonzero(np.asarray(fk['gt_ids']) == i)[0]
                if not len(m): ok = False; break
                chain.append((fk, m[0]))
            if not ok:
                continue
            pk = np.nonzero(np.asarray(past['gt_ids']) == i)[0][0]
            pb = past['gt_boxes'][pk]
            p = W @ np.linalg.inv(Wp) @ np.r_[pb[:3], 1.0]
            disp = np.hypot(cur['gt_boxes'][j, 0] - p[0], cur['gt_boxes'][j, 1] - p[1])
            P = np.array([wpos(fk, m) for fk, m in chain])
            chord_w = np.hypot(*(P[-1] - P[0])[:2]); arc_w = np.hypot(*np.diff(P[:, :2], axis=0).T).sum()
            step1 = np.hypot(*(P[-1] - P[-2])[:2]) * 10
            vs = np.array([np.hypot(*fk['gt_boxes'][m, 7:9]) for fk, m in chain])
            nm = cur['gt_names'][j]
            cls = 'vehicle' if nm.startswith('vehicle.') else ('walker' if 'walker' in nm else 'other')
            R[cls].append((disp, chord_w, arc_w, step1, v, vs[0], vs.mean()))
for cls, a in R.items():
    a = np.array(a)
    disp, chord, arc, step1, v, v0, vm = a.T
    q = lambda x: f"med {np.median(x):.3f} p90 {np.percentile(x, 90):.3f}"
    print(f"[{cls}] n={len(a)}")
    print("  |disp(lidar 변환)/1s - v_now|      ", q(abs(disp - v)))
    print("  |disp - chord(world npc2world)|      ", q(abs(disp - chord)))
    print("  |arc_10step - v_mean(11프레임)|      ", q(abs(arc - vm)))
    print("  |chord - v_mean|                     ", q(abs(chord - vm)))
    print("  |step1×10 - v_now| (10 Hz 가정 검사) ", q(abs(step1 - v)), " ratio med", f"{np.median(step1 / v):.3f}")
    print("  |v_now - v_past|(가감속)             ", q(abs(v - v0)))
    print("  disp/v_now ratio med", f"{np.median(disp / v):.3f}", " chord/arc med", f"{np.median(chord / np.maximum(arc, 1e-6)):.3f}")
