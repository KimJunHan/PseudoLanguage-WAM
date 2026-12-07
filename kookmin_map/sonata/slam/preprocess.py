"""2단계: INS 라이다 지도 전처리 → Autoware pointcloud_map.pcd + QGIS 용 BEV GeoTIFF.

- 동적 물체 제거: 캠퍼스 고리를 두 바퀴 돌았으므로(out_lap1, out_lap2) 두 바퀴 모두에서 보인 0.3 m 복셀만 남긴다.
  한 바퀴만 지나간 곳(두 궤적 중 하나에서 20 m 이상 떨어진 곳)은 그대로 둔다.
- 0.2 m voxel 경량화, 지면 기준 z (광장 원점의 노면 = 0).
- 좌표: EPSG:5186 축약 → UTM52 − 원점(make_lanelet2.ORIGIN) = Autoware map 프레임.
    python3 preprocess.py out out_lap1 out_lap2 out/final
출력: pointcloud_map.pcd(binary), ground_traj.npy(궤적 t,x,y,z_노면 5186축약), bev_intensity_5186.tif, bev_height_5186.tif, stats.txt
"""
import os, sys
import numpy as np
from scipy.spatial import cKDTree
from osgeo import gdal, osr

sys.path.insert(0, "/home/user/sv/sonata/map/tools")
import make_lanelet2 as ml  # noqa: E402

VOX_CMP, VOX_OUT = 0.3, 0.2
BOTH_R = 20.0          # 두 바퀴 궤적 모두에서 이 거리 안이면 '두 바퀴 모두 관측 구역'
INS_H_ABOVE_GROUND = None   # 추정


def load(d):
    z = np.load(f"{d}/map_points.npz")
    return z["xyz"].astype(np.float64), z["intensity"].astype(np.float32), np.load(f"{d}/traj.npy")


def vkey(P, s):
    k = np.floor(P / s).astype(np.int64)
    return k[:, 0] * 73856093 ^ k[:, 1] * 19349663 ^ k[:, 2] * 83492791


def main():
    d_all, d1, d2, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    P, I, traj = load(d_all)
    P1, _, t1 = load(d1)
    P2, _, t2 = load(d2)
    k1, k2 = np.unique(vkey(P1, VOX_CMP)), np.unique(vkey(P2, VOX_CMP))
    kk = vkey(P, VOX_CMP)
    both = np.isin(kk, k1, assume_unique=False) & np.isin(kk, k2, assume_unique=False)
    del P1, P2
    d_1 = cKDTree(t1[:, 1:3]).query(P[:, :2])[0]
    d_2 = cKDTree(t2[:, 1:3]).query(P[:, :2])[0]
    overlap = (d_1 < BOTH_R) & (d_2 < BOTH_R)
    keep = both | ~overlap
    st = [f"입력 점 {len(P):,}", f"두 바퀴 관측 구역 점 {overlap.sum():,} 중 한 바퀴에서만 보인 점(동적/노이즈) 제거 {(overlap & ~both).sum():,}"]
    P, I = P[keep], I[keep]
    # 궤적 아래 노면 높이: 궤적 점 주변 반경 2 m, 궤적 높이 - 3 … - 0.5 m 사이 점의 중앙값
    tree = cKDTree(P)
    gz = np.full(len(traj), np.nan)
    for i in range(0, len(traj)):
        idx = tree.query_ball_point(traj[i, 1:4], 2.5)
        if not idx: continue
        z = P[idx, 2]; dz = traj[i, 3] - z
        m = (dz > 0.5) & (dz < 3.0)
        if m.sum() > 20:
            gz[i] = np.median(z[m])
    ok = ~np.isnan(gz)
    h_ins = float(np.median(traj[ok, 3] - gz[ok]))
    st.append(f"INS 지상고 추정 {h_ins:.2f} m (궤적 {ok.sum()}/{len(traj)} 점에서)")
    gz[~ok] = np.interp(traj[~ok, 0], traj[ok, 0], gz[ok])
    gtraj = np.c_[traj[:, 0], traj[:, 1], traj[:, 2], gz]
    np.save(f"{out}/ground_traj.npy", gtraj)
    # 원점 노면 높이: 광장(ORIGIN)에서 가장 가까운 궤적점의 노면
    j = np.argmin(np.hypot(gtraj[:, 1] - ml.ORIGIN[0], gtraj[:, 2] - ml.ORIGIN[1]))
    z0 = gz[j]
    st.append(f"원점(광장) 노면 타원체고 {z0:.2f} m (궤적에서 {np.hypot(gtraj[j,1]-ml.ORIGIN[0], gtraj[j,2]-ml.ORIGIN[1]):.1f} m)")
    open(f"{out}/z0.txt", "w").write(f"{z0:.3f}\n")
    # 경량화
    key = vkey(P, VOX_OUT)
    _, u = np.unique(key, return_index=True)
    P, I = P[u], I[u]
    st.append(f"0.2 m voxel 후 점 {len(P):,}")
    near = cKDTree(gtraj[:, 1:3]).query(P[:, :2])[1]
    rel_h = (P[:, 2] - gz[near]).astype(np.float32)          # 가장 가까운 궤적점의 노면 기준 높이
    np.savez_compressed(f"{out}/static_5186.npz", xyz=P.astype(np.float32), intensity=I, rel_h=rel_h)
    # map 프레임 변환
    s5186 = osr.SpatialReference(); s5186.ImportFromEPSG(5186); s5186.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    utm = osr.SpatialReference(); utm.ImportFromEPSG(32652); utm.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    T = osr.CoordinateTransformation(s5186, utm)
    ox, oy, _ = T.TransformPoint(ml.ORIGIN[0] + ml.X_OFF, ml.ORIGIN[1] + ml.Y_OFF)
    xy = np.array(T.TransformPoints(np.c_[P[:, 0] + ml.X_OFF, P[:, 1] + ml.Y_OFF]))[:, :2]
    M = np.c_[xy[:, 0] - ox, xy[:, 1] - oy, P[:, 2] - z0].astype(np.float32)
    write_pcd(f"{out}/pointcloud_map.pcd", M, I)
    st.append(f"map 프레임 범위 x {M[:,0].min():.0f}~{M[:,0].max():.0f} y {M[:,1].min():.0f}~{M[:,1].max():.0f} z {M[:,2].min():.1f}~{M[:,2].max():.1f}")
    # BEV GeoTIFF (EPSG:5186, 0.2 m): 반사강도 최대, 높이(노면 기준 z0) 최대
    r = 0.2
    x0, y0 = np.floor(P[:, :2].min(0) / r) * r
    nx = int((P[:, 0].max() - x0) / r) + 1; ny = int((P[:, 1].max() - y0) / r) + 1
    ix = ((P[:, 0] - x0) / r).astype(int); iy = (ny - 1 - (P[:, 1] - y0) / r).astype(int)
    lin = iy * nx + ix
    inten = np.zeros(nx * ny, np.float32); np.maximum.at(inten, lin, I)
    hgt = np.full(nx * ny, -1e3, np.float32); np.maximum.at(hgt, lin, (P[:, 2] - z0).astype(np.float32))
    g = rel_h < 0.3
    gint = np.zeros(nx * ny, np.float32); np.maximum.at(gint, lin[g], I[g])
    relh = np.full(nx * ny, -1e3, np.float32); np.maximum.at(relh, lin, rel_h.astype(np.float32))
    relh[relh < -999] = np.nan
    for name, arr in (("bev_intensity_5186.tif", gint), ("bev_relheight_5186.tif", relh)):
        drv = gdal.GetDriverByName("GTiff")
        ds = drv.Create(f"{out}/{name}", nx, ny, 1, gdal.GDT_Float32, ["COMPRESS=DEFLATE", "TILED=YES"])
        ds.SetGeoTransform((x0 + ml.X_OFF, r, 0, y0 + ml.Y_OFF + ny * r, 0, -r))
        sr = osr.SpatialReference(); sr.ImportFromEPSG(5186); ds.SetProjection(sr.ExportToWkt())
        b = ds.GetRasterBand(1); b.WriteArray(arr.reshape(ny, nx)); b.SetNoDataValue(float("nan") if name.startswith("bev_rel") else 0.0)
        ds = None
    st.append(f"BEV {nx}x{ny} @ {r} m → {out}/bev_*.tif")
    open(f"{out}/stats.txt", "w").write("\n".join(st) + "\n"); print("\n".join(st))


def write_pcd(path, xyz, inten):
    n = len(xyz)
    hdr = (f"VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {n}\nHEIGHT 1\n"
           f"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {n}\nDATA binary\n")
    with open(path, "wb") as f:
        f.write(hdr.encode()); f.write(np.c_[xyz, inten].astype(np.float32).tobytes())


if __name__ == "__main__":
    main()
