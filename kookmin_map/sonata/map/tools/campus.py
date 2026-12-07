"""국민대 캠퍼스 경계(정릉동 861-1) 추출 + 경계 안 건물만 별도 레이어로."""
import shutil, shapefile
D = "/home/user/sv/sonata/map/kookmin/"
def save_like(src, dst, shapes_recs, fields):
    w = shapefile.Writer(D + dst, shapeType=5, encoding="utf-8"); w.fields = fields
    for s, r in shapes_recs: w.shape(s); w.record(*r)
    w.close(); shutil.copy(D + src + ".prj", D + dst + ".prj"); open(D + dst + ".cpg", "w").write("UTF-8")
def inside(pt, ring):
    x, y = pt; c = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: c = not c
    return c
p = shapefile.Reader(D + "연속지적도", encoding="utf-8")
camp = [(p.shape(i), p.record(i)) for i in range(len(p)) if p.record(i)[3] == "서울특별시 성북구 정릉동" and p.record(i)[4] == "861-1"]
save_like("연속지적도", "국민대_캠퍼스경계", camp, p.fields[1:])
s = camp[0][0]; parts = list(s.parts) + [len(s.points)]
rings = [s.points[parts[k]:parts[k + 1]] for k in range(len(parts) - 1)]
xs = [q[0] for q in s.points]; ys = [q[1] for q in s.points]
print("campus parcel:", len(camp), "rings", len(rings), f"bbox {max(xs)-min(xs):.0f} x {max(ys)-min(ys):.0f} m")
b = shapefile.Reader(D + "건물통합정보", encoding="utf-8")
keep = []
for i in range(len(b)):
    sh = b.shape(i); pts = sh.points[:sh.parts[1] if len(sh.parts) > 1 else len(sh.points)]
    c = (sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts))
    if sum(inside(c, r) for r in rings) % 2: keep.append((sh, b.record(i)))
save_like("건물통합정보", "국민대_건물", keep, b.fields[1:])
print("campus buildings:", len(keep))
