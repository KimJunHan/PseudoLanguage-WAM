# 수정(2026-12-03): B2D 폐쇄루프 정지(stuck) 구간 진단(새 파일, 읽기 전용). save/<route>/metas/*.json(10 Hz: speed, plan_temp=plan_speed_5hz?,
#   wp_*, desired_speed, throttle, brake) 와 score_n*/ 기록(status, infractions)으로 장시간 저속 구간을 찾고, 그 구간에서 계획 끝점이 0 에 가까운지 본다.
import glob, json, os, sys, collections
import numpy as np

def load_records(root):
    recs = {}
    for f in glob.glob(os.path.join(root, 'score_n*', '*.json')):
        if os.path.basename(f) == 'merged.json':
            continue
        j = json.load(open(f))
        for r in j['_checkpoint']['records']:
            recs[os.path.basename(f)[:-5] + '_' + r['save_name']] = r
    return recs

def scan(root, min_stuck_s=10.0, v_thr=0.3):
    recs = load_records(root)
    out = []
    for name, r in recs.items():
        d = os.path.join(root, 'save', name, 'metas')
        if not os.path.isdir(d):
            continue
        fs = sorted(os.listdir(d))
        sp, pe, pe1, ds, thr, brk = [], [], [], [], [], []
        for f in fs:
            m = json.load(open(os.path.join(d, f)))
            sp.append(m['speed'])
            pt = np.asarray(m['plan_temp'])
            pe.append(float(np.linalg.norm(pt[-1])))   # 마지막 점(평가 출력 기준)
            pe1.append(float(np.linalg.norm(pt[0])))
            ds.append(m.get('desired_speed', np.nan)); thr.append(m['throttle']); brk.append(m['brake'])
        sp = np.asarray(sp); pe = np.asarray(pe); ds = np.asarray(ds)
        dt = 0.1  # metas 는 2 프레임(20 Hz)마다 = 10 Hz
        low = sp < v_thr
        segs = []
        i = 0
        while i < len(low):
            if low[i]:
                j = i
                while j < len(low) and low[j]:
                    j += 1
                if (j - i) * dt >= min_stuck_s:
                    segs.append((i, j))
                i = j
            else:
                i += 1
        stuck_t = sum((j - i) * dt for i, j in segs)
        seg_pe = np.concatenate([pe[i:j] for i, j in segs]) if segs else np.zeros(0)
        out.append(dict(name=name, status=r['status'], score=r['scores']['score_composed'], rc=r['scores']['score_route'],
                        dur=len(sp) * dt, stuck_s=stuck_t, n_seg=len(segs),
                        seg_plan_end_med=float(np.median(seg_pe)) if len(seg_pe) else np.nan,
                        seg_plan_end_frac_lt1=float((seg_pe < 1.0).mean()) if len(seg_pe) else np.nan,
                        last_seg_plan_end_med=float(np.median(pe[segs[-1][0]:segs[-1][1]])) if segs else np.nan,
                        last_seg_end_at_end=(segs[-1][1] == len(sp)) if segs else False,
                        blocked=len(r['infractions']['vehicle_blocked']) > 0,
                        speed_med_moving=float(np.median(sp[~low])) if (~low).any() else 0.0,
                        segs=[(i * dt, j * dt, float(np.median(pe[i:j])), float(np.median(ds[i:j]))) for i, j in segs]))
    return out

if __name__ == '__main__':
    root = sys.argv[1]
    res = scan(root)
    json.dump(res, open(sys.argv[2], 'w'), indent=1, default=float)
    st = collections.Counter(r['status'] for r in res)
    print(root, len(res), dict(st))
    fail = [r for r in res if r['status'] != 'Completed']
    for r in sorted(res, key=lambda r: -r['stuck_s'])[:45]:
        print(f"{r['status'][:26]:26s} DS {r['score']:6.1f} RC {r['rc']:6.1f} dur {r['dur']:6.1f} stuck {r['stuck_s']:6.1f} "
              f"planEnd(stuck) med {r['seg_plan_end_med']:.2f} frac<1m {r['seg_plan_end_frac_lt1']:.2f} lastSegAtEnd {r['last_seg_end_at_end']} {r['name'][:70]}")
