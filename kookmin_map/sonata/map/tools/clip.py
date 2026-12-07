"""서울 전체 SHP 에서 국민대 주변(bbox)만 잘라 UTF-8 SHP 로 저장."""
import math, shutil, sys, os
import shapefile

def tm(lon, lat, lon0, lat0, k0, fe, fn):  # GRS80 횡메르카토르 정방향
    a, f = 6378137.0, 1/298.257222101; e2 = f*(2-f); ep2 = e2/(1-e2)
    def M(p):
        return a*((1-e2/4-3*e2**2/64-5*e2**3/256)*p-(3*e2/8+3*e2**2/32+45*e2**3/1024)*math.sin(2*p)
                  +(15*e2**2/256+45*e2**3/1024)*math.sin(4*p)-(35*e2**3/3072)*math.sin(6*p))
    p, l = math.radians(lat), math.radians(lon-lon0)
    N = a/math.sqrt(1-e2*math.sin(p)**2); T = math.tan(p)**2; C = ep2*math.cos(p)**2; A = l*math.cos(p)
    x = fe + k0*N*(A+(1-T+C)*A**3/6+(5-18*T+T*T+72*C-58*ep2)*A**5/120)
    y = fn + k0*(M(p)-M(math.radians(lat0))+N*math.tan(p)*(A*A/2+(5-T+9*C+4*C*C)*A**4/24+(61-58*T+T*T+600*C-330*ep2)*A**6/720))
    return x, y

LON0, LON1, LAT0, LAT1 = 126.984, 127.008, 37.600, 37.621   # 국민대 + 정릉로·북악산로 여유
CRS = {"5186": (127.0, 38.0, 1.0, 200000, 600000), "5179": (127.5, 38.0, 0.9996, 1000000, 2000000)}
src, dst, epsg = sys.argv[1], sys.argv[2], sys.argv[3]
pts = [tm(lo, la, *CRS[epsg]) for lo in (LON0, LON1) for la in (LAT0, LAT1)]
bx0, by0 = min(p[0] for p in pts), min(p[1] for p in pts); bx1, by1 = max(p[0] for p in pts), max(p[1] for p in pts)
print("bbox", epsg, [round(v) for v in (bx0, by0, bx1, by1)])
r = shapefile.Reader(src, encoding="cp949", encodingErrors="replace")
w = shapefile.Writer(dst, shapeType=r.shapeType, encoding="utf-8")
w.fields = r.fields[1:]
n = 0
for i in range(len(r)):
    s = r.shape(i)
    if not hasattr(s, "bbox") or s.bbox[2] < bx0 or s.bbox[0] > bx1 or s.bbox[3] < by0 or s.bbox[1] > by1:
        continue
    w.shape(s); w.record(*r.record(i)); n += 1
w.close()
shutil.copy(os.path.splitext(src)[0] + ".prj", dst + ".prj")
open(dst + ".cpg", "w").write("UTF-8")
print(os.path.basename(dst), n, "features of", len(r))
