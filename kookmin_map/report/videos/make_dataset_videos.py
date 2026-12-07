"""발표용 데이터셋 장면 영상 (bag 원본에서 직접): 컨테이너 안에서
  /opt/hipad-venv/bin/python report/videos/make_dataset_videos.py [v1|v2|all]
v1_dataset_6cam.mp4 : 6 카메라 + LiDAR 한 스캔 BEV + 정합 궤적 위 현재 위치, 지상(야간·우천) / 지하 진입 경사로 / 지하 통로 3 구간 (2 배속)
v2_rgb_seg.mp4      : 앞 카메라 RGB 와 Mask2Former(Mapillary) 분할 결과(도로 / 비도로 / 차량·사람), 지상 구간 1 Hz 표본 → 8 fps
※ 내부 발표용: 원본 카메라 영상은 공개 묶음(release)에 넣지 않는다."""
import sys, glob, os, json, ast, bisect, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from mcap.reader import make_reader
W = "/workspace/sv"; BAG = f"{W}/sonata/map/in_door_kookmin_sonata_bag/20261117_180007"; H = f"{W}/sonata/hdmap"; OUT = f"{W}/report/videos"
FONT = "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf"; F = {s: ImageFont.truetype(FONT, s) for s in (14, 16, 20, 24)}
LV = json.load(open(f"{H}/s3_georef/full/levels.json")); T0 = LV["t_start"]; UG = LV["underground"]
TR = np.loadtxt(f"{H}/s3_georef/full/traj_5186.tum"); TT = TR[:, 0]
NAVY = (100, 56, 31)  # BGR
ORDER = [("cam5", "앞-왼"), ("cam0", "앞"), ("cam1", "앞-오른"), ("cam4", "뒤-왼"), ("cam3", "뒤"), ("cam2", "뒤-오른")]
FILES = sorted(glob.glob(f"{BAG}/*.mcap"), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))


def is_ug(t): return any(a <= t <= b for a, b in UG)


def text(img, items):
    """items: (x, y, 글, 크기, RGB)"""
    im = Image.fromarray(img[:, :, ::-1]); d = ImageDraw.Draw(im)
    for x, y, s, sz, c in items: d.text((x, y), s, font=F[sz], fill=c)
    img[:] = np.asarray(im)[:, :, ::-1]


def images(topics, t0, t1):
    """bag 상대 [t0, t1] s 의 (log_time_s, topic, BGR) 순서대로"""
    a, b = int((T0 + t0) * 1e9), int((T0 + t1) * 1e9)
    for f in FILES:
        with open(f, "rb") as fh:
            r = make_reader(fh); st = r.get_summary().statistics
            if st.message_end_time < a or st.message_start_time > b: continue
            for sch, ch, msg in r.iter_messages(topics=topics, start_time=a, ending_at=b):
                # sensor_msgs/CompressedImage CDR: JPEG 은 메시지 끝부분, SOI 마커부터 자름
                raw = msg.data; k = raw.find(b"\xff\xd8")
                if k < 0: continue
                im = cv2.imdecode(np.frombuffer(raw[k:], np.uint8), cv2.IMREAD_COLOR)
                if im is not None: yield msg.log_time / 1e9, ch.topic, im


def traj_panel(t, w, h, trail=60.0):
    """정합 궤적(EPSG:5186) 전체 회색, 지하 붉은색, 지나온 길 남색, 현재 위치 점"""
    p = np.full((h, w, 3), 250, np.uint8); xy = TR[:, 1:3]
    lo, hi = xy.min(0) - 10, xy.max(0) + 10; s = min((w - 20) / (hi[0] - lo[0]), (h - 40) / (hi[1] - lo[1]))
    P = ((xy - lo) * s).astype(int); P[:, 1] = h - 10 - P[:, 1]; P[:, 0] += 10
    ug = np.array([is_ug(x) for x in TT[::5]])
    for i in range(0, len(P) - 5, 5):
        cv2.line(p, tuple(P[i]), tuple(P[i + 5]), (90, 90, 220) if ug[i // 5] else (190, 190, 190), 1, cv2.LINE_AA)
    i = min(bisect.bisect_left(TT, t), len(TT) - 1); j = max(0, bisect.bisect_left(TT, t - trail))
    cv2.polylines(p, [P[j:i + 1].reshape(-1, 1, 2)], False, NAVY, 2, cv2.LINE_AA); cv2.circle(p, tuple(P[i]), 6, (0, 140, 255), -1, cv2.LINE_AA)
    return p, i


SCANS = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{W}/sonata/slam/data/scans/*.npy"))


def lidar_panel(t, w, h, R=35.0):
    """그 시각 VLP-32C 한 스캔 위에서 본 모습 (전방 위쪽), 높이로 색"""
    p = np.full((h, w, 3), 18, np.uint8); k = min(bisect.bisect_left(SCANS, int(t * 1e9)), len(SCANS) - 1)
    a = np.load(f"{W}/sonata/slam/data/scans/{SCANS[k]}.npy"); a = a[(np.abs(a[:, 0]) < R) & (np.abs(a[:, 1]) < R * w / h)]
    s = h / (2 * R); u = (w / 2 - a[:, 1] * s).astype(int); v = (h / 2 - a[:, 0] * s).astype(int)
    c = cv2.applyColorMap(np.clip((a[:, 2] + 2.0) / 5.0 * 255, 0, 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
    m = (u >= 0) & (u < w) & (v >= 0) & (v < h); p[v[m], u[m]] = c[m]
    cv2.rectangle(p, (w // 2 - 5, h // 2 - 10), (w // 2 + 5, h // 2 + 10), (255, 255, 255), 1)
    return p


def writer(path, w, h, fps):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "medium", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def v1():
    SEG = [("① 지상 교내 도로 — 야간·우천, RTK 고정", 200, 30), ("② 지하주차장 진입 경사로 — RTK 끊김, LiDAR-IMU SLAM 만", 768, 30), ("③ 지하주차장 통로 — 기둥·주차 차량 밀집", 1200, 30)]
    Wd, Hd, cw, ch = 1280, 720, 426, 240; pw = writer(f"{OUT}/v1_dataset_6cam.mp4", Wd, Hd, 20); topics = [f"/{c}/image_raw/compressed" for c, _ in ORDER]
    for title, t0, dur in SEG:
        last = {}; nxt = T0 + t0; n = 0
        for ts, tp, im in images(topics, t0, t0 + dur):
            last[tp] = cv2.resize(im, (cw, ch), interpolation=cv2.INTER_AREA)
            if ts < nxt or len(last) < 6: continue
            nxt += 0.1; fr = np.full((Hd, Wd, 3), 245, np.uint8)
            for q, (c, nm) in enumerate(ORDER):
                x, y = (q % 3) * (cw + 1), (q // 3) * (ch + 1); fr[y:y + ch, x:x + cw] = last[f"/{c}/image_raw/compressed"]
            yb = 2 * (ch + 1) + 4; hb = Hd - yb
            tp_, i = traj_panel(ts, cw, hb); fr[yb:, 0:cw] = tp_; fr[yb:, cw + 1:2 * cw + 1] = lidar_panel(ts, cw, hb)
            v = np.linalg.norm(TR[min(i + 1, len(TR) - 1), 1:3] - TR[max(i - 1, 0), 1:3]) / max(TT[min(i + 1, len(TT) - 1)] - TT[max(i - 1, 0)], 1e-3)
            fr[yb:, 2 * cw + 2:] = (100, 56, 31)
            items = [(10 + (q % 3) * (cw + 1), 6 + (q // 3) * (ch + 1), f"{c} {nm}", 14, (255, 255, 255)) for q, (c, nm) in enumerate(ORDER)]
            items += [(cw + 10, yb + 6, "VLP-32C 한 스캔 (위에서, 높이 색)", 14, (255, 255, 255)), (10, yb + 6, "정합 궤적 (붉은색 = 지하)", 14, (40, 40, 40)),
                      (2 * cw + 16, yb + 14, title.split(" — ")[0], 24, (255, 255, 255)), (2 * cw + 16, yb + 50, title.split(" — ")[1], 16, (220, 230, 255)),
                      (2 * cw + 16, yb + 100, f"bag 시각 {ts - T0:7.1f} s   속도 {v * 3.6:4.1f} km/h", 16, (255, 255, 255)),
                      (2 * cw + 16, yb + 130, "위치: " + ("지하 — RTK 끊김, SLAM 만" if is_ug(ts) else "지상 — RTK 고정해"), 16, (255, 210, 160) if is_ug(ts) else (255, 255, 255)),
                      (2 * cw + 16, yb + 170, "Sonata DN8 · 6 cam 10 Hz · 2 배속", 14, (190, 205, 235))]
            text(fr, items); pw.stdin.write(fr.tobytes()); n += 1
        print(title, n, "frames", flush=True)
    pw.stdin.close(); pw.wait()


def v2():
    meta = json.load(open(f"{H}/s4_label/seg/seg_meta.json")); id2 = meta["id2label"]; id2 = ast.literal_eval(id2) if isinstance(id2, str) else id2
    road = set(ast.literal_eval(meta["road_ids"]) if isinstance(meta["road_ids"], str) else meta["road_ids"]); non = set(ast.literal_eval(meta["nonroad_ids"]) if isinstance(meta["nonroad_ids"], str) else meta["nonroad_ids"])
    lut = np.zeros((256, 3), np.uint8)
    for k, nm in id2.items():
        k = int(k)
        if k in road: lut[k] = (60, 200, 60)
        elif k in non: lut[k] = (200, 60, 200)
        elif nm in ("Car", "Bus", "Truck", "Motorcycle", "Bicycle", "Person", "Bicyclist", "Motorcyclist", "Other Rider", "Other Vehicle", "Caravan", "Trailer", "On Rails", "Wheeled Slow"): lut[k] = (0, 200, 255)
    stamps = sorted(int(os.path.basename(f)[:-4]) for f in glob.glob(f"{H}/s4_label/seg/cam0/*.png"))
    stamps = [s for s in stamps if not is_ug(s / 1e9)][::3]; want = set(stamps); Wd, Hd = 1280, 720; pw = writer(f"{OUT}/v2_rgb_seg.mp4", Wd, Hd, 8)
    t_lo, t_hi = stamps[0] / 1e9 - T0 - 0.2, stamps[-1] / 1e9 - T0 + 0.2; si = 0; n = 0
    for ts, tp, im in images(["/cam0/image_raw/compressed"], t_lo, t_hi):
        if si >= len(stamps) or ts * 1e9 < stamps[si] - 60e6: continue
        while si < len(stamps) and ts * 1e9 > stamps[si] + 60e6: si += 1
        if si >= len(stamps): break
        sg = cv2.imread(f"{H}/s4_label/seg/cam0/{stamps[si]}.png", cv2.IMREAD_GRAYSCALE); si += 1
        if sg is None: continue
        rgb = cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA); col = cv2.resize(lut[sg][:, :, ::-1].copy(), (640, 360), interpolation=cv2.INTER_NEAREST)
        ov = rgb.copy(); m = col.any(2); ov[m] = (0.35 * rgb[m] + 0.65 * col[m]).astype(np.uint8)
        fr = np.full((Hd, Wd, 3), 245, np.uint8); fr[0:360, 0:640] = rgb; fr[0:360, 640:1280] = ov
        tp_, i = traj_panel(ts, 640, 356); fr[364:, 0:640] = tp_; fr[364:, 641:] = (100, 56, 31)
        rr = float(np.isin(sg, list(road)).mean()) * 100
        text(fr, [(10, 6, "cam0 원본 (야간·우천, 노출 125 ms)", 16, (255, 255, 255)), (650, 6, "Mask2Former Swin-L (Mapillary Vistas)", 16, (255, 255, 255)),
                  (10, 370, "정합 궤적 위 현재 위치", 14, (40, 40, 40)),
                  (660, 380, "S4 RGB 의미 분할 → BEV 도로 투표", 24, (255, 255, 255)),
                  (660, 425, "■ 도로 (차도·주차·횡단보도 등 9 클래스)", 16, (120, 220, 120)), (660, 452, "■ 비도로 (연석·보도·벽·식생 등 19 클래스)", 16, (230, 120, 230)),
                  (660, 479, "■ 차량·사람 (가림 → 투표 제외)", 16, (255, 200, 0)),
                  (660, 525, f"bag 시각 {ts - T0:6.1f} s   이 장면 도로 픽셀 {rr:4.1f} %", 16, (255, 255, 255)),
                  (660, 560, "각 화소를 0.2 m 지면 셀에 투영, 깊이로 가림 판정,", 14, (200, 215, 240)),
                  (660, 582, "셀마다 도로 득표율 r = N_road / (N_road + N_non)", 14, (200, 215, 240)),
                  (660, 620, "1 Hz 표본 3 장마다 1 장 · 8 fps", 14, (190, 205, 235))])
        pw.stdin.write(fr.tobytes()); n += 1
    pw.stdin.close(); pw.wait(); print("v2", n, "frames")


def v3():
    """S1–S2: GLIM 자세로 LiDAR 스캔을 0.5 s 마다 하나씩 정합 좌표(EPSG:5186)에 쌓아 지도가 생기는 과정 (지상 청색 / 지하 주황)"""
    from scipy.spatial.transform import Rotation as Rot
    Wd, Hd, MW = 1280, 720, 900; acc = np.zeros((Hd, MW, 3), np.float32); cnt = np.zeros((Hd, MW), np.float32)
    xy = TR[:, 1:3]; lo, hi = xy.min(0) - 25, xy.max(0) + 25; sc = min((MW - 20) / (hi[0] - lo[0]), (Hd - 20) / (hi[1] - lo[1]))
    def px(P): u = ((P[:, 0] - lo[0]) * sc + 10).astype(int); v = (Hd - 10 - (P[:, 1] - lo[1]) * sc).astype(int); return u, v
    tq = np.arange(TT[0] + 1, TT[-1] - 1, 0.5); pw = writer(f"{OUT}/v3_slam_map_build.mp4", Wd, Hd, 25); per = 4; n = 0; npts = 0
    for k0 in range(0, len(tq), per):
        for t in tq[k0:k0 + per]:
            j = min(bisect.bisect_left(SCANS, int(t * 1e9)), len(SCANS) - 1); a = np.load(f"{W}/sonata/slam/data/scans/{SCANS[j]}.npy")[::4]
            a = a[np.linalg.norm(a[:, :2], axis=1) < 40]; i = min(bisect.bisect_left(TT, t), len(TT) - 1)
            R = Rot.from_quat(TR[i, 4:8]).as_matrix(); P = a[:, :3] @ R.T + TR[i, 1:4]; u, v = px(P)
            m = (u >= 0) & (u < MW) & (v >= 0) & (v < Hd); col = np.array((40, 150, 255) if is_ug(t) else (230, 170, 90), np.float32)
            np.add.at(acc, (v[m], u[m]), col); np.add.at(cnt, (v[m], u[m]), 1); npts += int(m.sum())
        fr = np.full((Hd, Wd, 3), 14, np.uint8); c = np.maximum(cnt, 1)[..., None]; img = (acc / c) * np.clip(np.log1p(cnt) / 3.0, 0, 1)[..., None]
        fr[:, :MW] = np.clip(img + 14, 0, 255).astype(np.uint8)
        i = min(bisect.bisect_left(TT, t), len(TT) - 1); u, v = px(TR[: i + 1, 1:3]); pts = np.stack([u, v], 1)[::10].reshape(-1, 1, 2)
        cv2.polylines(fr, [pts], False, (255, 255, 255), 1, cv2.LINE_AA); cv2.circle(fr, (int(u[-1]), int(v[-1])), 7, (0, 220, 255), -1, cv2.LINE_AA)
        cv2.circle(fr, (int(u[-1]), int(v[-1])), int(40 * sc), (0, 220, 255), 1, cv2.LINE_AA)
        fr[:, MW:] = (100, 56, 31); ug = is_ug(t)
        text(fr, [(MW + 20, 24, "S1 LiDAR-IMU SLAM 지도 누적", 24, (255, 255, 255)),
                  (MW + 20, 70, f"bag 시각 {t - T0:6.0f} / {TT[-1] - T0:.0f} s", 20, (255, 255, 255)),
                  (MW + 20, 104, f"누적 점 {npts / 1e6:5.1f} M (스캔 1/4 표본)", 16, (220, 230, 255)),
                  (MW + 20, 140, "현재: " + ("지하 — RTK 끊김, SLAM 만" if ug else "지상 — RTK 고정해"), 20, (255, 200, 120) if ug else (150, 210, 255)),
                  (MW + 20, 200, "■ 지상 점", 16, (90, 170, 230)), (MW + 20, 226, "■ 지하주차장 점 (B1–B3 겹쳐 보임)", 16, (255, 150, 40)),
                  (MW + 20, 252, "─ 주행 궤적, ○ 스캔 반경 40 m", 16, (255, 255, 255)),
                  (MW + 20, 310, "GLIM: 스캔–서브맵 정합 + IMU 사전적분", 16, (220, 230, 255)), (MW + 20, 336, "+ GNSS 사전정보로 전역 최적화", 16, (220, 230, 255)),
                  (MW + 20, 380, "S2 정합: RTK 고정해 16,266 쌍", 16, (220, 230, 255)), (MW + 20, 406, "Umeyama SE(3) → EPSG:5186", 16, (220, 230, 255)),
                  (MW + 20, 432, "RMSE 0.141 m (수평 0.137, 수직 0.030)", 16, (255, 255, 255)),
                  (MW + 20, 680, "실제 1,946 s 주행을 약 40 s 로", 14, (190, 205, 235))])
        pw.stdin.write(fr.tobytes()); n += 1
    pw.stdin.close(); pw.wait(); print("v3", n, "frames")


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    if w in ("v1", "all"): v1()
    if w in ("v2", "all"): v2()
    if w in ("v3", "all"): v3()
