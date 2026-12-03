"""B2D 48 모드 후보 집합의 우회(횡 이동) 포함 여부와 선택-충돌 관계 (2026-12-03, CPU, 기존 기록 읽기만).
입력: results/b2d_action_head_20261202/act_s0_{split}.npz (배포 GRPO full_s0 EMA 개방 루프 기록, 2 Hz 키프레임).
  reg (n, 4, 48, 6, 2) = [temp_5hz, spat_2m, temp_2hz, spat_5m] 누적 궤적(x 횡, y 전진), gt = temp 2 Hz GT,
  sel_dep = 배포 선택 모드(spat_2m cls argmax), coll_box (n, 48) = 배포 box 재채점 충돌 표시(temp_2hz).
"""
import sys, json, numpy as np, collections
sys.path.insert(0, '/home1/irteam/data-vol1/src/HiP-AD_refactor/tools/b2d_diag')
from b2d220_cause_loss_20261203 import T2G
split = sys.argv[1] if len(sys.argv) > 1 else 'val'
d = np.load(f'/home1/irteam/data-vol1/src/HiP-AD_refactor/results/b2d_action_head_20261202/act_s0_{split}.npz', allow_pickle=True)
ev = d['ev']; reg = d['reg']; gt = d['gt']; sel = d['sel_dep']; col = d['coll_box'] > 0.5; sc = d['scene']
typ = np.array([s.split('_Town')[0] for s in sc]); grp = np.array([T2G.get(t, 'OTHER') for t in typ])
n = len(gt); ii = np.arange(n)
t2 = reg[:, 2]                       # (n, 48, 6, 2) temp 2 Hz
s5 = reg[:, 3]                       # spat 5 m (30 m)
gx3 = gt[:, -1, 0]; gy3 = gt[:, -1, 1]
end_x = t2[:, :, -1, 0]              # (n, 48)
out = {}
lat_range = end_x.max(1) - end_x.min(1)
s5_range = s5[:, :, 3, 0].max(1) - s5[:, :, 3, 0].min(1)   # 20 m 지점 횡 범위
out['all_ev'] = dict(n=int(ev.sum()), lat_range_3s_med=float(np.median(lat_range[ev])),
                     lat_range_3s_p90=float(np.percentile(lat_range[ev], 90)),
                     spat20m_lat_range_med=float(np.median(s5_range[ev])), spat20m_lat_range_p90=float(np.percentile(s5_range[ev], 90)))
for thr in (1.0, 1.5, 2.5):
    m = ev & (np.abs(gx3) >= thr) & (gy3 >= 3) & np.isin(grp, ['BYPASS', 'NUDGE'])
    if m.sum() == 0:
        continue
    e_sel = np.abs(end_x[ii, sel] - gx3)[m]
    e_orc = np.abs(end_x - gx3[:, None]).min(1)[m]
    reach = (np.sign(end_x) == np.sign(gx3)[:, None]) & (np.abs(end_x) >= 0.5 * np.abs(gx3)[:, None])
    out[f'bypass_gt_lat_ge_{thr}'] = dict(
        n=int(m.sum()), clips=int(len(set(sc[m]))), gt_lat_med=float(np.median(np.abs(gx3[m]))),
        sel_lat_err_med=float(np.median(e_sel)), oracle48_lat_err_med=float(np.median(e_orc)),
        frac_any_mode_reaches_half_gt_lat=float(reach[m].any(1).mean()),
        frac_sel_reaches_half_gt_lat=float(reach[ii, sel][m].mean()),
        lat_range_3s_med=float(np.median(lat_range[m])))
# 선택-충돌: 배포 선택 모드가 충돌 표시인데 충돌 없는 모드가 있는가
for g in ['ALL', 'BYPASS', 'NUDGE', 'JUNCTION', 'MERGE', 'DEBRIS', 'EBRAKE_OTHER']:
    m = ev if g == 'ALL' else ev & (grp == g)
    if m.sum() == 0:
        continue
    cs = col[ii, sel][m]; anyfree = (~col[m]).any(1); allc = col[m].all(1)
    # 충돌 없는 모드 중 횡으로 1 m 넘게 다른 모드(우회 후보)가 있는가
    free_lat = ((~col) & (np.abs(end_x - end_x[ii, sel][:, None]) > 1.0)).any(1)[m]
    gomask = (gy3 >= 3)[m]
    out[f'col_{g}'] = dict(n=int(m.sum()), sel_col=float(cs.mean()), all48_col=float(allc.mean()),
                           sel_col_but_free_exists=float((cs & anyfree).mean()),
                           sel_col_but_free_lateral_gt1m=float((cs & free_lat).mean()),
                           go_frames_sel_col=float(cs[gomask].mean()) if gomask.any() else None)
json.dump(out, open(f'/home1/irteam/data-vol1/src/HiP-AD_refactor/results/b2d_closedloop_improve_20261203/candidate_coverage_{split}.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
