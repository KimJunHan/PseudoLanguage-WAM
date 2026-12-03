"""미완주 경로 마지막 정지 구간의 계획 출력 분해 (2026-12-03, CPU, 기존 metas 읽기만).
정지 프레임(speed < 0.1)에서 마지막 60 s 만: plan_temp(PID 종방향, plan_speed_5hz) 와 plan_spat(PID 조향, spat_2m 12 m).
  zero  = plan_temp 가 모두 0 (선택 모드 속도 묶음 3 개가 모두 충돌 → rescore_speed 강제 0)
  intent_lat = plan_spat 12 m 끝 |x| ≥ 1.5 m (공간 경로가 옆으로 비켜 감 = 우회 의도)
"""
import json, glob, os, sys, re, collections, numpy as np
ROOT = '/home1/irteam/data-vol1/src/HiP-AD_refactor'
cl = json.load(open(f'{ROOT}/results/b2d_closedloop_improve_20261203/cause_loss.json'))
res = collections.defaultdict(lambda: collections.Counter()); per = []
for x in cl['rows']:
    if x['status'] in ('Completed', 'Perfect'):
        continue
    base = f"{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_fold{x['fold']}/b2d220/save"
    ds = sorted(glob.glob(f"{base}/*RouteScenario_{x['route']}_rep0_*"), key=os.path.getmtime)
    if not ds:
        continue
    fs = sorted(glob.glob(ds[-1] + '/metas/*.json'))
    fs = fs[-600:]   # 마지막 60 s(0.1 s 간격)
    c = collections.Counter()
    for f in fs:
        try:
            m = json.load(open(f))
        except Exception:
            continue
        if abs(m['speed']) >= 0.1:
            continue
        pt = np.array(m['plan_temp']); ps = np.array(m['plan_spat'])
        z = bool(np.all(pt == 0)); lat = abs(ps[-1, 0]) >= 1.5
        c['n'] += 1; c['zero'] += z; c['lat'] += lat; c['zero_lat'] += z and lat; c['go'] += m['desired_speed'] >= 0.4
        c['go_lat'] += (m['desired_speed'] >= 0.4) and lat
    if c['n'] == 0:
        continue
    per.append(dict(fold=x['fold'], route=x['route'], group=x['group'], type=x['type'], n=c['n'],
                    zero=c['zero'] / c['n'], lat=c['lat'] / c['n'], zero_lat=c['zero_lat'] / c['n'], go=c['go'] / c['n']))
    for k, v in c.items():
        res[x['group']][k] += v
    res[x['group']]['routes'] += 1
out = {g: dict(routes=v['routes'], stall_frames=v['n'], f_zero=v['zero'] / v['n'], f_spat_lat=v['lat'] / v['n'],
               f_zero_and_lat=v['zero_lat'] / v['n'], f_go=v['go'] / v['n'], f_go_and_lat=v['go_lat'] / v['n'])
       for g, v in res.items()}
json.dump(dict(groups=out, routes=per), open(f'{ROOT}/results/b2d_closedloop_improve_20261203/stall_plan_intent.json', 'w'), indent=1)
for g, v in sorted(out.items(), key=lambda kv: -kv[1]['stall_frames']):
    print(g, json.dumps({k: round(vv, 3) if isinstance(vv, float) else vv for k, vv in v.items()}))
