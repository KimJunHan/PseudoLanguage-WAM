"""CARLA 용 평탄화 점군: z = 국부 노면 기준 높이(rel_h). CARLA OpenDRIVE 월드(평지 z=0)와 NDT 정합용.
    python3 flatten_pcd.py out/final OUT_DIR
"""
import sys, numpy as np
sys.path.insert(0, "/home/user/sv/sonata/map/tools"); import make_lanelet2 as ml
from osgeo import osr
from preprocess import write_pcd
src, out = sys.argv[1:3]
z = np.load(f"{src}/static_5186.npz"); P = z["xyz"].astype(float); I = z["intensity"]; rh = z["rel_h"].astype(float)
keep = rh < 60
P, I, rh = P[keep], I[keep], rh[keep]
s5186 = osr.SpatialReference(); s5186.ImportFromEPSG(5186); s5186.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
utm = osr.SpatialReference(); utm.ImportFromEPSG(32652); utm.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
T = osr.CoordinateTransformation(s5186, utm)
ox, oy, _ = T.TransformPoint(ml.ORIGIN[0] + ml.X_OFF, ml.ORIGIN[1] + ml.Y_OFF)
xy = np.array(T.TransformPoints(np.c_[P[:, 0] + ml.X_OFF, P[:, 1] + ml.Y_OFF]))[:, :2]
M = np.c_[xy[:, 0] - ox, xy[:, 1] - oy, rh].astype(np.float32)
write_pcd(f"{out}/pointcloud_map.pcd", M, I)
print(f"평탄화 점군 {len(M):,} 점, z {M[:,2].min():.1f}~{M[:,2].max():.1f} → {out}/pointcloud_map.pcd")
