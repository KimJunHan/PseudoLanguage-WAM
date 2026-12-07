"""3단계: bag(INS 궤적 + 라이다 정적 지도)으로 도로망(roads.json) 기하 보정 → roads_bag.json.

도로마다 2 m 간격 station 에서
  - 주행선: 궤적 점의 횡방향 오프셋(정/역방향 중앙값)
  - 도로 가장자리: 주행선에서 바깥으로 가며 '노면보다 0.12 m 이상 높은 점'(연석·벽·주차차량)이 처음 나오는 곳,
    또는 평탄한 노면 점이 끊기는 곳 (좌/우)
  - 보정량 c = 양쪽 가장자리 중점 (없으면 양방향 주행선 중점, 한 방향뿐이면 주행선에서 0.7 m 도로 중앙 쪽)
을 구해 중심선을 옆으로 c 만큼 옮긴다. 폭은 가장자리 간격의 중앙값 → lane_w(차로폭, 2.6~3.5 m).
교차로 중심은 거기 닿는 도로 끝 보정 벡터의 평균으로 옮긴다. 궤적이 없는 도로(r4·r9)는 그대로.
도로망에 없는 궤적 구간(20 m 이상)은 새 도로로 추가하고 양 끝을 기존 도로에 붙여 교차로를 만든다.
    python3 fix_roads.py data out/final ../map/lanelet2/roads.json ../map/lanelet2/roads_bag.json
출력: roads_bag.json, fix_roads_preview.png(정사영상), fix_roads_bev.png(BEV 반사강도 위)
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
import ins_map as M

LANE_W_DEF, STEP, HALF_SP = 3.5, 2.0, 0.7
OBST_H, FLAT_H, BIN, LOOK = 0.12, 0.08, 0.25, 12.0
NEW_MIN = 20.0


def resample(p, step):
    p = np.asarray(p, float)
    seg = np.hypot(*np.diff(p, axis=0).T); keep = np.r_[True, seg > 1e-6]; p = p[keep]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    t = np.linspace(0, s[-1], max(2, int(round(s[-1] / step)) + 1))
    return np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])]


def smooth1(v, w):
    v = np.asarray(v, float); out = v.copy(); h = w // 2
    for i in range(len(v)):
        seg = v[max(0, i - h): i + h + 1]; seg = seg[~np.isnan(seg)]
        out[i] = np.median(seg) if len(seg) else np.nan
    return out


def smooth_poly(p, w=7, max_turn=12.0, iters=6):
    """폴리라인 이동평균(끝점 고정). 내부(양끝 3점 제외) 꺾임각이 max_turn° 아래가 될 때까지 최대 iters 회.
    끝 3점의 꺾임은 교차로 중심 이동 때문이며 make_lanelet2 의 TRIM(11 m) 으로 잘려 나간다."""
    p = np.asarray(p, float).copy()
    if len(p) < w + 6: return p
    k = np.ones(w) / w; h = w // 2
    for _ in range(iters):
        dv = np.diff(p, axis=0); ang = np.abs(np.degrees(np.diff(np.unwrap(np.arctan2(dv[:, 1], dv[:, 0])))))
        if ang[3:-3].max() < max_turn: break
        q = p.copy()
        for d in range(2): q[h:-h, d] = np.convolve(p[:, d], k, mode="valid")
        p = q
    return p


def main():
    d, final, src, dst = sys.argv[1:5]
    nav = M.Nav(d); rel = (nav.t - nav.t0) / 60
    ok = np.zeros(len(nav.t), bool)
    for a, b in M.GROUND_WINDOWS_MIN: ok |= (rel >= a) & (rel < b)
    ok &= nav.status == 4
    P = nav.pos[ok][:, :2]
    keep = [0]
    for i in range(1, len(P)):
        if np.hypot(*(P[i] - P[keep[-1]])) >= 1.0: keep.append(i)
    P = P[keep]; H = np.gradient(P, axis=0); H /= np.linalg.norm(H, axis=1, keepdims=True)
    ptree = cKDTree(P)
    z = np.load(f"{final}/static_5186.npz"); X = z["xyz"].astype(float); RH = z["rel_h"].astype(float)
    near = RH < 3.0
    X, RH = X[near], RH[near]
    xtree = cKDTree(X[:, :2])
    R = json.load(open(src)); roads, J = R["roads"], {k: np.array(v, float) for k, v in R["junctions"].items()}
    new_roads, info, lane_w, jvec = {}, {}, {}, {k: [] for k in J}
    matched = np.zeros(len(P), bool)
    # 궤적 점 → 최근접 도로 (인접 도로의 궤적이 섞이지 않게)
    rs = {name: resample(pts, STEP) for name, pts in roads.items()}
    owner = np.full(len(P), "", dtype=object); bestd = np.full(len(P), np.inf)
    for name, c in rs.items():
        dd, _ = cKDTree(c).query(P)
        m = dd < bestd; owner[m] = name; bestd[m] = dd[m]
    JC = np.array(list(J.values()))
    MIN_ST, J_EXCL = 8, 12.0
    for name, pts in roads.items():
        c = rs[name]; D = np.gradient(c, axis=0); D /= np.linalg.norm(D, axis=1, keepdims=True)
        N = np.c_[D[:, 1], -D[:, 0]]                       # 오른쪽 법선
        n = len(c); corr = np.full(n, np.nan); width = np.full(n, np.nan); src_ = [""] * n
        own = np.flatnonzero((owner == name) & (bestd < 9.0))
        otree = cKDTree(P[own]) if len(own) else None
        for k in range(n):
            if np.hypot(*(JC - c[k]).T).min() < J_EXCL or otree is None:
                continue
            idx = [own[i] for i in otree.query_ball_point(c[k], 9.0)]
            off_f, off_b = [], []
            for i in idx:
                dv = P[i] - c[k]; lon = dv @ D[k]; lat = dv @ N[k]
                if abs(lon) > 1.5 or abs(H[i] @ D[k]) < 0.71: continue      # 도로 방향 ±45° 밖(회차 고리 등) 제외
                matched[i] = True
                (off_f if H[i] @ D[k] > 0 else off_b).append(lat)
            of = np.median(off_f) if len(off_f) >= 2 else np.nan
            ob = np.median(off_b) if len(off_b) >= 2 else np.nan
            if np.isnan(of) and np.isnan(ob): continue
            both = not (np.isnan(of) or np.isnan(ob))
            drv = (of + ob) / 2 if both else (of - HALF_SP if not np.isnan(of) else ob + HALF_SP)
            drv_line = (of + ob) / 2 if both else (of if not np.isnan(of) else ob)
            # 가장자리: 주행선에서 바깥으로, 0.5 m 빈. 장애물 = 빈의 30% 분위 높이 > 0.15, 평탄 = 중앙값 |h| < 0.10 & 점 5개 이상
            jdx = xtree.query_ball_point(c[k] + N[k] * drv_line, LOOK + 1)
            eL = eR = np.nan
            if len(jdx) > 30:
                Q = X[jdx]; dv = Q[:, :2] - c[k]; lon = dv @ D[k]; lat = dv @ N[k] - drv_line; h = RH[jdx]
                m = np.abs(lon) <= 1.0; lat, h = lat[m], h[m]
                B = 0.5; nb = int(2 * LOOK / B); bi = np.clip(((lat + LOOK) / B).astype(int), 0, nb - 1)
                kind = np.zeros(nb, int)        # 0 없음, 1 평탄, 2 장애물
                for b in range(nb):
                    hb = h[bi == b]
                    if len(hb) < 5: continue
                    if np.percentile(hb, 30) > 0.15: kind[b] = 2
                    elif abs(np.median(hb)) < 0.10: kind[b] = 1
                mid = nb // 2
                def edge(step):
                    b = mid; bad = 0
                    while 0 <= b < nb:
                        if kind[b] == 2: return (b + 0.5) * B - LOOK
                        bad = bad + 1 if kind[b] == 0 else 0
                        if bad >= 2: return (b - 1 + 0.5) * B - LOOK
                        b += step
                    return np.nan
                eL, eR = edge(-1), edge(+1)
            if not (np.isnan(eL) or np.isnan(eR)) and (eR - eL) >= 3.5:
                cc = drv_line + (eL + eR) / 2; width[k] = eR - eL
                if abs(cc - drv) < 2.5:
                    corr[k] = cc; src_[k] = "curb"; continue
            corr[k] = drv; src_[k] = "drv"
        has = ~np.isnan(corr)
        if has.sum() < MIN_ST:
            new_roads[name] = c; info[name] = f"궤적 station {has.sum()} < {MIN_ST} (그대로)"; continue
        cs = smooth1(corr, 9)
        ii = np.flatnonzero(~np.isnan(cs))
        cs = np.interp(np.arange(n), ii, cs[ii])
        cs = np.convolve(np.pad(cs, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        cs = np.clip(cs, -5, 5)
        w = np.nanmedian(width) if np.isfinite(width).sum() >= 3 else np.nan
        lw = float(np.clip(w / 2 - 0.1, 2.6, LANE_W_DEF)) if not np.isnan(w) else LANE_W_DEF
        lane_w[name] = round(lw, 2)
        newc = c + N * cs[:, None]
        for end in (0, -1):
            dj = np.hypot(*(JC - c[end]).T); j = int(dj.argmin())
            if dj[j] < 1.5:
                jvec[list(J)[j]].append(N[end] * cs[end])
        new_roads[name] = newc
        info[name] = (f"보정 중앙값 {np.median(cs[has]):+.2f} m (p10/p90 {np.percentile(cs[has],10):+.2f}/{np.percentile(cs[has],90):+.2f}),"
                      f" curb {src_.count('curb')}/{has.sum()} station, 도로폭 {w:.1f} m → lane_w {lw:.2f}")
    # 교차로 이동
    Jn = {}
    for jn, v in jvec.items():
        Jn[jn] = J[jn] + (np.mean(v, axis=0) if v else 0)
    def move_end(pts, end, target, n_taper=8):
        pts = np.asarray(pts, float).copy(); shift = target - pts[end]
        n = min(n_taper, len(pts) - 1)
        for k in range(n + 1):
            wgt = 1.0 - k / n
            pts[end - k if end == -1 else k] += shift * wgt
        return pts
    for name, pts in new_roads.items():
        pts = np.asarray(pts, float)
        for end in (0, -1):
            for jn in J:
                if np.hypot(*(np.asarray(roads[name])[end] - J[jn])) < 1.5:
                    pts = move_end(pts, end, Jn[jn])
        new_roads[name] = pts
    # 새 도로: 도로망에 안 붙은 궤적 run (도로에서 9 m 안이면 교차로 근처라 station 이 없어도 '붙은' 것으로)
    matched |= bestd < 9.0
    runs, i = [], 0
    um = ~matched
    while i < len(P):
        if um[i]:
            j = i
            while j + 1 < len(P) and um[j + 1]: j += 1
            if (j - i) >= NEW_MIN: runs.append((i, j))
            i = j + 1
        else: i += 1
    added = []
    for a, b in runs:
        run = P[max(a - 1, 0): b + 2].copy()
        if any(np.median(cKDTree(np.asarray(new_roads[r_])).query(run)[0]) < 6.0 for r_ in added):
            continue                                         # 다른 바퀴의 같은 구간
        # 이동평균
        k = np.ones(7) / 7; q = run.copy()
        if len(run) > 7:
            for dd in range(2): q[3:-3, dd] = np.convolve(run[:, dd], k, mode="valid")
        run = q
        ends = {}
        for end in (0, -1):
            best = None
            for name, pts in new_roads.items():
                pts = np.asarray(pts); dd = np.hypot(*(pts - run[end]).T); kk = int(dd.argmin())
                if best is None or dd[kk] < best[2]: best = (name, kk, dd[kk])
            name, kk, dist = best
            if dist > 15: ends[end] = None; continue
            pts = np.asarray(new_roads[name])
            # 기존 교차로 근처면 그 교차로로
            jn_hit = [jn for jn in Jn if np.hypot(*(pts[kk] - Jn[jn])) < 15]
            if jn_hit:
                ends[end] = ("J", jn_hit[0]); run = move_end(run, end, Jn[jn_hit[0]]); continue
            if kk <= 2 or kk >= len(pts) - 3:          # 도로 끝(막다른 길) → 끝을 교차로로
                jn = f"J{len(Jn) + 1}"; Jn[jn] = pts[0] if kk <= 2 else pts[-1]
                ends[end] = ("J", jn); run = move_end(run, end, Jn[jn]); continue
            jn = f"J{len(Jn) + 1}"; Jn[jn] = pts[kk].copy()
            new_roads[name + "a"] = pts[: kk + 1]; new_roads[name + "b"] = pts[kk:]
            lane_w[name + "a"] = lane_w[name + "b"] = lane_w.get(name, LANE_W_DEF)
            info[name + "a"] = info[name + "b"] = f"{name} 를 새 교차로 {jn} 에서 분할"
            del new_roads[name]; lane_w.pop(name, None); info.pop(name, None)
            ends[end] = ("J", jn); run = move_end(run, end, Jn[jn])
        if ends[0] is not None and ends[0] == ends[-1] and np.sum(np.hypot(*np.diff(run, axis=0).T)) < 80:
            continue                                         # 같은 교차로로 돌아오는 짧은 고리는 버림
        rn = f"r{len(new_roads) + 1}"
        new_roads[rn] = run; lane_w[rn] = 3.0
        info[rn] = f"새 도로(궤적) {np.sum(np.hypot(*np.diff(run, axis=0).T)):.0f} m, 끝 {ends[0]} / {ends[-1]}"
        added.append(rn)
    # 분할로 생긴 짧은 막다른 조각(회차 고리 잔재) 제거: 한쪽 끝이 교차로가 아니고 60 m 미만
    JC2 = np.array(list(Jn.values()))
    for name in list(new_roads):
        if name in roads: continue                      # 원래 도로는 유지
        pts = np.asarray(new_roads[name]); L = np.sum(np.hypot(*np.diff(pts, axis=0).T))
        at_j = [np.hypot(*(JC2 - pts[e]).T).min() < 1.5 for e in (0, -1)]
        if not all(at_j) and L < 60:
            info[name] = f"분할 뒤 남은 막다른 조각 {L:.0f} m → 제거"; del new_roads[name]; lane_w.pop(name, None)
    # 다른 도로 위에 겹쳐 놓인 조각 제거 (예: 분할 뒤 남은 회차 고리 조각): 점의 절반 이상이 다른 도로에서 5 m 안
    for name in list(new_roads):
        pts = resample(new_roads[name], 2.0)
        others = [np.asarray(v) for k, v in new_roads.items() if k != name]
        dmin = np.min([cKDTree(o).query(pts)[0] for o in others], axis=0)
        if (dmin < 5.0).mean() > 0.5:
            info[name] = f"다른 도로와 겹침({(dmin < 5.0).mean():.0%}) → 제거"; del new_roads[name]; lane_w.pop(name, None)
    for name in new_roads:                           # 보정·분할로 생긴 꺾임 제거 (끝점 = 교차로 중심 유지)
        new_roads[name] = smooth_poly(resample(new_roads[name], 2.0))
        dv = np.diff(new_roads[name], axis=0); ang = np.abs(np.degrees(np.diff(np.unwrap(np.arctan2(dv[:, 1], dv[:, 0])))))
        if len(ang) > 6 and ang[3:-3].max() >= 12: print(f"  {name}: 내부 최대 꺾임 {ang[3:-3].max():.0f}° 남음")
    out = {"junctions": {k: [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in Jn.items()},
           "roads": {k: [[round(float(a), 2), round(float(b), 2)] for a, b in resample(v, 4.0)] for k, v in new_roads.items()},
           "lane_w": lane_w}
    # 교차로 중심은 정확히 유지 (resample 이 끝점을 보존하므로 OK)
    json.dump(out, open(dst, "w"), indent=1, ensure_ascii=False)
    for k, v in info.items(): print(f"{k:5s} {v}")
    print("교차로", {k: [round(float(a), 1) for a in v] for k, v in Jn.items()})
    preview(roads, out["roads"], J, Jn, P, matched, final, dst)


def preview(old, new, J, Jn, P, matched, final, dst):
    import subprocess
    from PIL import Image, ImageDraw
    x0, y0, x1, y1, r = 440, 660, 1005, 1015, 0.4
    base = os.path.splitext(dst)[0]
    for kind in ("ortho", "bev"):
        tmp = base + ".base.png"
        srcf = "/home/user/sv/sonata/map/kookmin_ortho_5186.tif" if kind == "ortho" else f"{final}/bev_intensity_5186.tif"
        extra = [] if kind == "ortho" else ["-scale", "0", "60", "0", "255", "-ot", "Byte"]
        subprocess.run(["gdal_translate", "-q", "-projwin", str(x0 + M.X_OFF), str(y1 + M.Y_OFF), str(x1 + M.X_OFF), str(y0 + M.Y_OFF),
                        "-tr", str(r), str(r), "-of", "PNG", *extra, srcf, tmp], check=True)
        im = Image.open(tmp).convert("RGB"); dr = ImageDraw.Draw(im)
        tp = lambda x, y: ((x - x0) / r, (y1 - y) / r)
        for pts in old.values(): dr.line([tp(*q) for q in pts], fill=(255, 220, 0), width=2)
        for i in range(len(P)):
            px, py = tp(*P[i]); dr.ellipse([px - 1, py - 1, px + 1, py + 1], fill=(255, 255, 255) if matched[i] else (255, 0, 255))
        for pts in new.values(): dr.line([tp(*q) for q in pts], fill=(0, 230, 255), width=3)
        for jn, c in Jn.items():
            px, py = tp(*c); dr.ellipse([px - 6, py - 6, px + 6, py + 6], outline=(255, 60, 60), width=3); dr.text((px + 8, py - 8), jn, fill=(255, 60, 60))
        im.save(f"{base}_{kind}.png" if kind == "bev" else base + "_preview.png"); os.remove(tmp)
        if os.path.exists(tmp + ".aux.xml"): os.remove(tmp + ".aux.xml")


if __name__ == "__main__":
    main()
