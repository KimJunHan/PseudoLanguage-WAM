"""B2D 220 폐쇄 루프 격차 분해 (2026-12-02, CPU 전용, 기존 결과 읽기만).

경로별 DS 손실 = 100 - R*P 를
  (1) 미완주 몫 100 - R  -> 종료 상태(TickRuntime / Agent got blocked / route deviation)
  (2) 위반 몫  R*(1-P)   -> 위반 유형별로 log 몫(n_i*log p_i / log P) 비례 배분
으로 나눈다. 220 평균으로 나누면 DS 점 손실이 된다.
SR 실패는 주원인 하나로 셈: 미완주 > 충돌(보행자>차량>배치물) > 신호 > 정지 > 긴급차 > 차로 밖 > 기타.
"""
import json, math, re, sys, collections, glob, os
ROOT = '/home1/irteam/data-vol1/src/HiP-AD_refactor'
OUT = f'{ROOT}/results/b2d_closedloop_gap_20261202'
PEN = {'collisions_pedestrian': 0.5, 'collisions_vehicle': 0.6, 'collisions_layout': 0.65,
       'red_light': 0.7, 'stop_infraction': 0.8, 'scenario_timeouts': 0.7,
       'yield_emergency_vehicle_infractions': 0.7}
ABILITY = {
 "Overtaking": ['Accident', 'AccidentTwoWays', 'ConstructionObstacle', 'ConstructionObstacleTwoWays', 'HazardAtSideLaneTwoWays', 'HazardAtSideLane', 'ParkedObstacleTwoWays', 'ParkedObstacle', 'VehicleOpensDoorTwoWays'],
 "Merging": ['CrossingBicycleFlow', 'EnterActorFlow', 'HighwayExit', 'InterurbanActorFlow', 'HighwayCutIn', 'InterurbanAdvancedActorFlow', 'MergerIntoSlowTrafficV2', 'MergerIntoSlowTraffic', 'NonSignalizedJunctionLeftTurn', 'NonSignalizedJunctionRightTurn', 'NonSignalizedJunctionLeftTurnEnterFlow', 'ParkingExit', 'SequentialLaneChange', 'SignalizedJunctionLeftTurn', 'SignalizedJunctionRightTurn', 'SignalizedJunctionLeftTurnEnterFlow'],
 "Emergency_Brake": ['BlockedIntersection', 'DynamicObjectCrossing', 'HardBreakRoute', 'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight', 'ParkingCutIn', 'PedestrianCrossing', 'ParkingCrossingPedestrian', 'StaticCutIn', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian', 'ControlLoss'],
 "Give_Way": ['InvadingTurn', 'YieldToEmergencyVehicle'],
 "Traffic_Signs": ['BlockedIntersection', 'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight', 'PedestrianCrossing', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian', 'EnterActorFlow', 'CrossingBicycleFlow', 'NonSignalizedJunctionLeftTurn', 'NonSignalizedJunctionRightTurn', 'NonSignalizedJunctionLeftTurnEnterFlow', 'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight', 'PedestrianCrossing', 'SignalizedJunctionLeftTurn', 'SignalizedJunctionRightTurn', 'SignalizedJunctionLeftTurnEnterFlow', 'T_Junction', 'VanillaNonSignalizedTurn', 'VanillaSignalizedTurnEncounterGreenLight', 'VanillaSignalizedTurnEncounterRedLight', 'VanillaNonSignalizedTurnEncounterStopsign', 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian']}
HIPAD_ABIL = {'Merging': 50.00, 'Overtaking': 84.44, 'Emergency_Brake': 83.33, 'Give_Way': 40.00, 'Traffic_Signs': 72.10}
# 수정: 위 HiP-AD 능력 값 = HiP-AD 논문 Table 1 (docs/thesis_results_tables_20261201.md §3.2 에서 옮김)

def stype(r):
    return re.sub(r'_\d+$', '', r['scenario_name'])

def succ(r):
    if r['status'] not in ('Completed', 'Perfect'):
        return False
    return not any(v for k, v in r['infractions'].items() if k != 'min_speed_infractions')

def decompose(r):
    R = r['scores']['score_route']; P = r['scores']['score_penalty']
    ds = r['scores']['score_composed']
    loss = {}
    st = r['status']
    if R < 100 - 1e-6:
        key = {'Failed - TickRuntime': 'incomplete:TickRuntime(200 s)', 'Failed - Agent got blocked': 'incomplete:Agent blocked(60 s)',
               'Failed - Agent deviated from the route': 'incomplete:route deviation'}.get(st, 'incomplete:' + st)
        loss[key] = 100 - R
    logs = {}
    for k, v in r['infractions'].items():
        if k in PEN and v:
            logs[k] = len(v) * math.log(PEN[k])
        if k == 'outside_route_lanes' and v:
            s = 0.0
            for m in v:
                mm = re.search(r'\(([\d.]+)% of the completed route\)', m)
                if mm:
                    s += math.log(max(1e-6, 1 - float(mm.group(1)) / 100))
            logs[k] = s
    tot = sum(logs.values())
    if P < 1 - 1e-9 and tot < 0:
        for k, lv in logs.items():
            loss['penalty:' + k] = R * (1 - P) * lv / tot
    # 검산
    assert abs(sum(loss.values()) - (100 - ds)) < 0.6, (r['route_id'], loss, ds)
    return loss

def primary_fail(r):
    if succ(r):
        return None
    st = r['status']
    if st not in ('Completed', 'Perfect'):
        return {'Failed - TickRuntime': 'incomplete:TickRuntime', 'Failed - Agent got blocked': 'incomplete:blocked',
                'Failed - Agent deviated from the route': 'incomplete:route_dev'}.get(st, st)
    for k in ['collisions_pedestrian', 'collisions_vehicle', 'collisions_layout', 'red_light', 'stop_infraction',
              'yield_emergency_vehicle_infractions', 'scenario_timeouts', 'outside_route_lanes', 'route_dev', 'vehicle_blocked']:
        if r['infractions'].get(k):
            return k
    return 'other'

def load(path):
    d = json.load(open(path))
    return d['_checkpoint']['records']

def load_ckpts(pattern):
    recs = []
    for f in sorted(glob.glob(pattern)):
        try:
            recs += json.load(open(f))['_checkpoint']['records']
        except Exception as e:
            print('skip', f, e)
    return recs

def ability(recs):
    res = {}
    for ab, names in ABILITY.items():
        if ab == 'Traffic_Signs':
            continue
        sel = [r for r in recs if stype(r) in names]
        res[ab] = (100 * sum(succ(r) for r in sel) / len(sel), len(sel)) if sel else (None, 0)
    # Traffic_Signs: 공식 도구는 시나리오 성공(1회) + 교차로 통과 판정(1회) = 2 회 셈. 교차로 판정은 CARLA 지도가 필요해 경계만.
    sel = [r for r in recs if stype(r) in ABILITY['Traffic_Signs']]
    s1 = sum(succ(r) for r in sel)
    lo = sum((r['scores']['score_route'] >= 100 and not r['infractions']['red_light'] and not r['infractions']['stop_infraction']) for r in sel)
    hi = sum((r['scores']['score_route'] > 0 and not r['infractions']['red_light'] and not r['infractions']['stop_infraction']) for r in sel)
    n = 2 * len(sel)
    res['Traffic_Signs'] = ([100 * (s1 + lo) / n, 100 * (s1 + hi) / n], len(sel))
    return res

def summarize(recs, name):
    n = len(recs)
    ds = sum(r['scores']['score_composed'] for r in recs) / n
    sr = 100 * sum(succ(r) for r in recs) / n
    loss = collections.Counter()
    for r in recs:
        for k, v in decompose(r).items():
            loss[k] += v / n
    pf = collections.Counter(primary_fail(r) for r in recs if not succ(r))
    by_type = collections.defaultdict(list)
    for r in recs:
        by_type[stype(r)].append(r)
    types = {}
    for t, rs in by_type.items():
        tl = sum(100 - r['scores']['score_composed'] for r in rs) / n
        types[t] = dict(n=len(rs), ds=sum(r['scores']['score_composed'] for r in rs) / len(rs),
                        sr=100 * sum(succ(r) for r in rs) / len(rs), ds_loss_pts=tl,
                        abilities=[a for a, ns in ABILITY.items() if t in ns])
    ab = ability(recs)
    # 능력별 DS 손실 점(경로가 여러 능력에 겹치면 각각 셈)
    ab_loss = {a: sum(100 - r['scores']['score_composed'] for r in recs if stype(r) in ns) / n for a, ns in ABILITY.items()}
    return dict(name=name, n=n, ds=ds, sr=sr, loss_pts=dict(loss.most_common()), sr_fail_primary=dict(pf.most_common()),
                by_type=types, ability=ab, ability_ds_loss_pts=ab_loss,
                status=dict(collections.Counter(r['status'] for r in recs)))

def main():
    out = {}
    A = load(f'{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_foldA/b2d220/score_n16/merged.json')
    B = load(f'{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_foldB/b2d220/score_n16/merged.json')
    out['A'] = summarize(A, 'GRPO full_s0 EMA 220 fold A')
    out['B'] = summarize(B, 'GRPO full_s0 EMA 220 fold B')
    # 경로 짝 (두 폴드 평균)
    rid = lambda r: r['route_id'].split('_')[1]
    a = {rid(r): r for r in A}; b = {rid(r): r for r in B}
    both_fail = [k for k in a if not succ(a[k]) and not succ(b[k])]
    one_fail = [k for k in a if succ(a[k]) != succ(b[k])]
    out['pair'] = dict(both_fail=len(both_fail), one_fail=len(one_fail), both_succ=sum(succ(a[k]) and succ(b[k]) for k in a))
    # 비정상 종료(기반시설) 여부
    bad = [r['route_id'] for r in A + B if r['status'] not in ('Completed', 'Perfect', 'Failed - TickRuntime', 'Failed - Agent got blocked', 'Failed - Agent deviated from the route')]
    out['abnormal_status_routes'] = bad
    # 공식 HiP-AD 진단 r1 (부분) vs 우리 같은 경로
    off = load_ckpts(f'{ROOT}/evaluation/b2d_hipad_official_diag48_v2_off0_r1/custom_diag48_20261201/ckpt/n8/*.json')
    off = [r for r in off if r.get('status') and r['scores'].get('score_composed') is not None and r['status'] != 'Started']
    rows = []
    for r in off:
        k = rid(r)
        if k in a:
            rows.append(dict(route=k, type=stype(r), off_ds=r['scores']['score_composed'], off_status=r['status'], off_succ=succ(r),
                             ours_A=a[k]['scores']['score_composed'], ours_B=b[k]['scores']['score_composed'],
                             ours_succ=(succ(a[k]) + succ(b[k])) / 2))
    if rows:
        m = len(rows)
        out['official_diag48_r1_partial'] = dict(
            n=m, off_ds=sum(x['off_ds'] for x in rows) / m, ours_ds=sum((x['ours_A'] + x['ours_B']) / 2 for x in rows) / m,
            off_sr=100 * sum(x['off_succ'] for x in rows) / m, ours_sr=100 * sum(x['ours_succ'] for x in rows) / m,
            off_status=dict(collections.Counter(x['off_status'] for x in rows)), rows=rows,
            off_loss_pts=summarize([r for r in off if rid(r) in a], 'official')['loss_pts'],
            ours_loss_pts_A=summarize([a[x['route']] for x in rows], 'oursA')['loss_pts'],
            ours_loss_pts_B=summarize([b[x['route']] for x in rows], 'oursB')['loss_pts'])
    # Dev10
    for f in 'AB':
        p = f'{ROOT}/evaluation/b2d_grpo_full_s0_dev10_fold{f}/dev10/score_n2/merged.json'
        if os.path.exists(p):
            D = load(p)
            sub = [ (r['scores']['score_composed'], (a if f=='A' else b)[rid(r)]['scores']['score_composed']) for r in D if rid(r) in a]
            out[f'dev10_{f}'] = dict(n=len(D), ds=sum(r['scores']['score_composed'] for r in D) / len(D),
                                     same_routes_in_220=len(sub), ds_220_same_routes=sum(x[1] for x in sub) / max(1, len(sub)),
                                     ds_dev10_same=sum(x[0] for x in sub) / max(1, len(sub)))
    # 선택 실행 base r1 (학습 조각, 부분)
    sel = load_ckpts(f'{ROOT}/evaluation/b2d_agentfix_sel_base_r1/custom_cuts_all/ckpt/n8/*.json')
    sel = [r for r in sel if r['status'] != 'Started']
    if sel:
        out['sel_base_r1_partial'] = dict(n=len(sel), ds=sum(r['scores']['score_composed'] for r in sel) / len(sel),
                                          sr=100 * sum(succ(r) for r in sel) / len(sel),
                                          status=dict(collections.Counter(r['status'] for r in sel)))
    json.dump(out, open(f'{OUT}/gap_breakdown.json', 'w'), indent=1, ensure_ascii=False)
    # 화면 요약
    for f in 'AB':
        s = out[f]
        print(f"== {s['name']}: DS {s['ds']:.2f} SR {s['sr']:.2f} status {s['status']}")
        for k, v in s['loss_pts'].items(): print(f'   loss {k:45s} {v:6.2f}')
        print('   SR primary', s['sr_fail_primary'])
        print('   ability', {k: v for k, v in s['ability'].items()})
    print('pair', out['pair'], 'abnormal', out['abnormal_status_routes'])
    if 'official_diag48_r1_partial' in out:
        o = out['official_diag48_r1_partial']
        print('official partial', {k: v for k, v in o.items() if k != 'rows'})
    for k in ('dev10_A', 'dev10_B', 'sel_base_r1_partial'):
        print(k, out.get(k))

if __name__ == '__main__':
    main()
