# 수정(2026-11-30): 새 파일 — B2D train(학습 분할만) 전문가 행동 통계: (1) ControlLoss 에서 전문가 궤적이 'others'(dirtdebris) 박스를 지나가는가,
#   (2) 실패가 몰린 시나리오 유형별 전문가 정지 비율. CPU 전용.
import pickle, json, collections, re
import numpy as np
d = pickle.load(open('/home1/irteam/data-vol1/dl/b2d_v2/infos/b2d_infos_train.pkl', 'rb'))
by = collections.defaultdict(list)
for i, x in enumerate(d):
    by[x['folder']].append(i)
out = {"controlloss": {}, "stop_frac": {}}
cl_frames = cl_pass = cl_near = 0
stop = collections.defaultdict(lambda: [0, 0, 0])
for f, idx in by.items():
    idx = sorted(idx, key=lambda i: d[i]['frame_idx'])
    scen = f.split('/')[-1].split('_Town')[0]
    sp = np.array([np.linalg.norm(d[i]['ego_vel'][:2]) for i in idx])
    s = stop[scen]; s[0] += len(sp); s[1] += int((sp < 0.1).sum()); s[2] += 1
    if scen != "ControlLoss":
        continue
    pos = np.array([d[i]['ego_translation'][:2] for i in idx])
    for k, i in enumerate(idx):
        x = d[i]; m = x['gt_names'] == 'static.prop.dirtdebris01'
        m |= x['gt_names'] == 'static.prop.dirtdebris02'
        if not m.any():
            continue
        b = x['gt_boxes'][m]
        ahead = (b[:, 0] > 0) & (b[:, 0] < 15) & (np.abs(b[:, 1]) < 2.5)  # 자차 앞 15 m, 차로 폭 안
        if not ahead.any():
            continue
        cl_frames += 1
        fut = pos[k:k + 31]                                   # 3 s(10 Hz) 미래 위치(세계 → 자차)
        w2e = x['world2ego']
        fe = (w2e[:2, :2] @ fut.T).T + w2e[:2, 3]
        hit = False
        for bb in b[ahead]:
            c, sn = np.cos(-bb[6]), np.sin(-bb[6])
            rel = fe - bb[:2]
            lx = rel[:, 0] * c - rel[:, 1] * sn; ly = rel[:, 0] * sn + rel[:, 1] * c
            hit |= bool(((np.abs(lx) < bb[3] / 2 + 2.45) & (np.abs(ly) < bb[4] / 2 + 0.92)).any())
        cl_pass += int(hit)
        cl_near += int(sp[k] > 1.0)
out["controlloss"] = dict(frames_debris_ahead_15m=cl_frames, expert_future3s_overlaps_debris=cl_pass,
                          expert_speed_gt1=cl_near)
out["stop_frac"] = {k: dict(frames=v[0], stop_frac=round(v[1] / max(v[0], 1), 3), clips=v[2]) for k, v in sorted(stop.items())}
json.dump(out, open('/home1/irteam/data-vol1/src/HiP-AD_refactor/results/b2d_220_failure_diag_20261130/train_expert_stats.json', 'w'), indent=1)
print(json.dumps(out["controlloss"]))
for k, v in out["stop_frac"].items():
    print(f"{k:42} clips {v['clips']:4} stop_frac {v['stop_frac']}")
