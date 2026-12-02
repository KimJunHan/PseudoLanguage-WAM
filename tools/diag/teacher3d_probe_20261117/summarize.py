# 수정(2026-11-17): probe_results.json / text_eval.json → 마크다운 표(문서 작성용)
import json

OUT = "/home1/irteam/data-vol1/src/HiP-AD_refactor/results/diag_teacher3d_probe_20261117"
R = json.load(open(f"{OUT}/probe_results.json"))
D = R.get("_direct", {})
rows = [k for k in R if not k.startswith("_")]


def g(d, *ks):
    for k in ks:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return d if d != {} else "-"


print("| features | GT-box occ AUROC / IoU | LiDAR occ AUROC / IoU | radar-return occ AUROC | moving(GT) AUROC | moving(radar) AUROC | LiDAR log-range R² | box-vel err occupied / moving (m/s) | radar v_r R² / MAE | nearest obj xy R² / err m | nearest obj v R² / err |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for k in rows:
    r = R[k]
    print(f"| {k} | {g(r,'occ_gtbox','auroc')} / {g(r,'occ_gtbox','iou')} | {g(r,'occ_lidar','auroc')} / {g(r,'occ_lidar','iou')} | "
          f"{g(r,'occ_radar','auroc')} | {g(r,'moving_gtbox','auroc')} | {g(r,'moving_radar','auroc')} | {g(r,'lidar_logrange_72az','r2_vs_meanmap')} | "
          f"{g(r,'vel_gtbox_field','vel_err_on_gt_occupied')} / {g(r,'vel_gtbox_field','vel_err_on_gt_moving')} | "
          f"{g(r,'radar_radialvel_field','r2_on_radar_cells')} / {g(r,'radar_radialvel_field','mae_on_radar_cells')} | "
          f"{g(r,'knn0','r2_xy')} / {g(r,'knn0','center_err_m')} | {g(r,'knn0','r2_vxvy')} / {g(r,'knn0','vel_err')} |")
print()
print("| direct (no fit) | GT-box occ AUROC / AP / IoU | LiDAR occ AUROC / IoU | radar occ AUROC | moving(GT) AUROC | vel err occupied / moving |")
print("|---|---|---|---|---|---|")
for k, d in D.items():
    print(f"| {k} | {g(d,'occ_gtbox','auroc')} / {g(d,'occ_gtbox','ap')} / {g(d,'occ_gtbox','iou_at_th')} | {g(d,'occ_lidar','auroc')} / {g(d,'occ_lidar','iou_at_th')} | "
          f"{g(d,'occ_radar','auroc')} | {g(d,'moving_gtbox','auroc')} | {d.get('vel_err_on_gt_occupied')} / {d.get('vel_err_on_gt_moving')} |")
print()
print("| features | k=1..5 nearest: xy R² | center err m (mean-baseline) | v R² |")
print("|---|---|---|---|")
for k in rows:
    r = R[k]
    print(f"| {k} | " + " ".join(str(g(r, f'knn{s}', 'r2_xy')) for s in range(5)) + " | " +
          " ".join(f"{g(r, f'knn{s}', 'center_err_m')}({g(r, f'knn{s}', 'center_err_meanbaseline_m')})" for s in range(5)) + " | " +
          " ".join(str(g(r, f'knn{s}', 'r2_vxvy')) for s in range(5)) + " |")
