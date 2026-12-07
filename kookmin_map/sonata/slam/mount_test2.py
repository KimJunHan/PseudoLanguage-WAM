import numpy as np, mount_test as mt
from scipy.spatial.transform import Rotation as Rot
res = {}
for deg in (-0.7, -0.85, -1.0, -1.15, -1.3, -1.5):
    r = [round(mt.thickness(mt.Tm("y", deg), a), 1) for a in mt.wins]; res[deg] = np.mean(r)
    print(f"pitch {deg:+.2f}°", r, "평균", round(np.mean(r), 1), flush=True)
bp = min(res, key=res.get)
for rdeg in (-1.0, -0.5, 0.5, 1.0):
    T = mt.T0.copy(); T[:3, :3] = mt.T0[:3, :3] @ Rot.from_euler("yx", [bp, rdeg], degrees=True).as_matrix()
    r = [round(mt.thickness(T, a), 1) for a in mt.wins]
    print(f"pitch {bp:+.2f}° + roll {rdeg:+.1f}°", r, "평균", round(np.mean(r), 1), flush=True)
print("best pitch", bp)
