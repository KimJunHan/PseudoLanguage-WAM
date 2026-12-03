"""B2D 220 폴드 A·B 원인별 DS 손실 분해 (2026-12-03, CPU 전용, 기존 결과 읽기만).

경로 손실 분해는 tools/b2d_diag/b2d220_gap_breakdown_20261202.py 의 decompose() 를 그대로 쓴다
(미완주 몫 100 - R, 위반 몫 R(1-P) 을 log 벌점 비례 배분).
원인 군 배정(결과 전 고정 규칙, 시나리오 유형 + 11-30 기제 범주):
  1) 11-30 범주 C5(경로 이탈 → 벽) 이면 OFFROUTE, C3 이면 DEBRIS
  2) 그 밖에는 시나리오 유형 군(아래 GROUP)
정지 기제 비율은 results/b2d_220_failure_diag_20261130/stall_mechanism.json(정지 프레임 가중):
  f_zero = 선택 모드의 속도 프로파일 3 개가 모두 충돌(all_col) → 궤적 0 강제,
  f_lowdv = 정지 속도 묶음(0–0.4 m/s) 선택, f_go = 계획은 가자(≥0.4)인데 정지.
"""
import json, csv, re, sys, collections
ROOT = '/home1/irteam/data-vol1/src/HiP-AD_refactor'
sys.path.insert(0, f'{ROOT}/tools/b2d_diag')
from b2d220_gap_breakdown_20261202 import decompose, succ, stype, load  # noqa: E402

OUT = f'{ROOT}/results/b2d_closedloop_improve_20261203/cause_loss.json'
GROUP = {
    'BYPASS': ['AccidentTwoWays', 'ConstructionObstacleTwoWays', 'ParkedObstacleTwoWays', 'Accident',
               'ConstructionObstacle', 'ParkedObstacle', 'ParkingExit', 'ParkingCutIn', 'StaticCutIn',
               'ParkingCrossingPedestrian'],
    'NUDGE': ['VehicleOpensDoorTwoWays', 'HazardAtSideLaneTwoWays', 'HazardAtSideLane', 'InvadingTurn'],
    'JUNCTION': ['SignalizedJunctionLeftTurn', 'NonSignalizedJunctionLeftTurn', 'SignalizedJunctionLeftTurnEnterFlow',
                 'NonSignalizedJunctionLeftTurnEnterFlow', 'SignalizedJunctionRightTurn', 'NonSignalizedJunctionRightTurn',
                 'BlockedIntersection', 'OppositeVehicleTakingPriority', 'OppositeVehicleRunningRedLight',
                 'VehicleTurningRoute', 'VehicleTurningRoutePedestrian', 'EnterActorFlow', 'CrossingBicycleFlow',
                 'T_Junction', 'TJunction', 'VanillaNonSignalizedTurn', 'VanillaSignalizedTurnEncounterGreenLight',
                 'VanillaSignalizedTurnEncounterRedLight', 'VanillaNonSignalizedTurnEncounterStopsign'],
    'MERGE': ['HighwayExit', 'InterurbanActorFlow', 'InterurbanAdvancedActorFlow', 'MergerIntoSlowTraffic',
              'MergerIntoSlowTrafficV2', 'HighwayCutIn', 'SequentialLaneChange', 'LaneChange'],
    'DEBRIS': ['ControlLoss'],
    'EBRAKE_OTHER': ['HardBreakRoute', 'PedestrianCrossing', 'DynamicObjectCrossing', 'YieldToEmergencyVehicle'],
}
T2G = {t: g for g, ts in GROUP.items() for t in ts}


def cats():
    c = {}
    for row in csv.DictReader(open(f'{ROOT}/results/b2d_220_failure_diag_20261130/failing_routes.csv')):
        c[('A', row['route'])] = row['cat_A']
        c[('B', row['route'])] = row['cat_B']
    return c


def main():
    C = cats()
    mech = json.load(open(f'{ROOT}/results/b2d_220_failure_diag_20261130/stall_mechanism.json'))
    per = {}
    rows = []
    for fold in 'AB':
        recs = load(f'{ROOT}/evaluation/b2d_grpo_full_s0_b2d220_fold{fold}/b2d220/score_n16/merged.json')
        n = len(recs)
        for r in recs:
            rid = re.search(r'RouteScenario_(\d+)', str(r['route_id'])).group(1)
            t = stype(r)
            cat = C.get((fold, rid), '') or ''
            if cat.startswith('C5'):
                g = 'OFFROUTE_WALL'
            elif cat.startswith('C3') or t == 'ControlLoss':
                g = 'DEBRIS'
            else:
                g = T2G.get(t, 'OTHER:' + t)
            m = mech.get(f'{fold}:{rid}', {})
            rows.append(dict(fold=fold, route=rid, type=t, group=g, cat=cat, status=r['status'],
                             ds=r['scores']['score_composed'], succ=succ(r), loss=decompose(r),
                             stall_frames=m.get('stall_frames', 0), f_zero=m.get('f_zero'), f_lowdv=m.get('f_lowdv'),
                             f_go=m.get('f_go'), flips=m.get('flips_per_min')))
    # 집계: 군 × 손실 종류(두 폴드 평균 DS 점 = 경로 손실 합 / 440)
    agg = collections.defaultdict(lambda: collections.Counter())
    cnt = collections.defaultdict(lambda: collections.Counter())
    mechw = collections.defaultdict(lambda: collections.Counter())
    for x in rows:
        g = x['group']
        for k, v in x['loss'].items():
            kk = 'incomplete' if k.startswith('incomplete') else k.replace('penalty:', '')
            agg[g][kk] += v / 440.0
            agg[g]['_fold' + x['fold']] += v / 220.0
        cnt[g]['routes'] += 1
        cnt[g]['fail_sr'] += (not x['succ'])
        cnt[g]['incomplete'] += x['status'] not in ('Completed', 'Perfect')
        if x['status'] not in ('Completed', 'Perfect') and x['f_zero'] is not None:
            w = x['stall_frames']
            mechw[g]['frames'] += w
            for k in ('f_zero', 'f_lowdv', 'f_go'):
                mechw[g][k] += w * x[k]
    out = {}
    for g in agg:
        tot = sum(v for k, v in agg[g].items() if not k.startswith('_'))
        mw = mechw[g]
        out[g] = dict(ds_pts_total=tot, ds_pts_foldA=agg[g]['_foldA'], ds_pts_foldB=agg[g]['_foldB'],
                      by_kind={k: v for k, v in agg[g].most_common() if not k.startswith('_')},
                      routes_2folds=cnt[g]['routes'], sr_fail=cnt[g]['fail_sr'], incomplete=cnt[g]['incomplete'],
                      stall_mech=({k: mw[k] / mw['frames'] for k in ('f_zero', 'f_lowdv', 'f_go')} if mw['frames'] else None))
    tot_all = sum(v['ds_pts_total'] for v in out.values())
    res = dict(groups=dict(sorted(out.items(), key=lambda kv: -kv[1]['ds_pts_total'])), total=tot_all, rows=rows)
    json.dump(res, open(OUT, 'w'), indent=1, default=str)
    print(f'total loss (avg of folds) {tot_all:.2f}')
    print(f"{'group':16s} {'tot':>6s} {'A':>6s} {'B':>6s} {'incomp':>6s} {'veh':>5s} {'lay':>5s} {'lane':>5s} {'red':>5s} "
          f"{'oth':>5s} {'n':>4s} {'SRf':>4s} {'inc':>4s} zero/lowdv/go")
    for g, v in res['groups'].items():
        b = v['by_kind']
        oth = v['ds_pts_total'] - sum(b.get(k, 0) for k in ('incomplete', 'collisions_vehicle', 'collisions_layout',
                                                               'outside_route_lanes', 'red_light'))
        sm = v['stall_mech']
        sms = '' if sm is None else f"{sm['f_zero']:.2f}/{sm['f_lowdv']:.2f}/{sm['f_go']:.2f}"
        print(f"{g:16s} {v['ds_pts_total']:6.2f} {v['ds_pts_foldA']:6.2f} {v['ds_pts_foldB']:6.2f} {b.get('incomplete',0):6.2f} "
              f"{b.get('collisions_vehicle',0):5.2f} {b.get('collisions_layout',0):5.2f} {b.get('outside_route_lanes',0):5.2f} "
              f"{b.get('red_light',0):5.2f} {oth:5.2f} {v['routes_2folds']:4d} {v['sr_fail']:4d} {v['incomplete']:4d} {sms}")


if __name__ == '__main__':
    main()
