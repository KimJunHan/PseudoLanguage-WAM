"""발표용 CARLA 영상 (컨테이너 안): python3 report/videos/make_carla_videos.py [v6|v7|all]
v6_carla_rl.mp4   : CARLA 국민대 월드 폐루프 — 같은 시드에서 PID 기본 제어기 vs +post 정책 (추적 카메라), 실패 사례(연석 정지)
                    프레임: rl/carla_rl_eval.py --video logs/carla_video ... 로 저장한 jpg + meta.json
v7_carla_drive.mp4: S7 — HiP-AD 지도 + Autoware 주행 기록(drive13) 자세 재생 (report/videos/carla_drive_replay.py)"""
import sys, os, json, glob, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_scenario_videos import text, writer, OUT
V = "/workspace/sv/logs/carla_video"; W, H = 1280, 720
NAVY, WHITE, OK, BAD = (70, 35, 20), (255, 255, 255), (120, 230, 120), (255, 120, 110)   # BGR 배경, RGB 글자


def ep(name):
    d = os.path.join(V, name); m = json.load(open(os.path.join(d, "meta.json")))
    return m, sorted(glob.glob(os.path.join(d, "0*.jpg")))


def card(w, lines, n=30):
    img = np.full((H, W, 3), NAVY, np.uint8); text(img, [(90, 260 + 60 * i, s, 22 if i == 0 else 18, WHITE if i == 0 else (200, 215, 240)) for i, s in enumerate(lines)])
    for _ in range(n): w.stdin.write(img.tobytes())


def verdict(m):
    if m["success"]: return "성공 (통과)", OK
    if m["collided"]: return "충돌", BAD
    return "시간 초과 (정지)", BAD


def pair(w, title, left, right, step=1):
    (ml, fl), (mr, fr) = ep(left), ep(right); n = max(len(fl), len(fr))
    for i in range(0, n, step):
        img = np.full((H, W, 3), NAVY, np.uint8)
        for j, (m, fs, x0, lab) in enumerate([(ml, fl, 0, "PID 기본 제어기"), (mr, fr, 640, "제안 정책 occl+post+rlag")]):
            k = min(i, len(fs) - 1); im = cv2.resize(cv2.imread(fs[k]), (636, 358)); img[150:508, x0 + 2:x0 + 638] = im
            fm = m["frames"][min(k, len(m["frames"]) - 1)]; done = i >= len(fs) - 1
            items = [(x0 + 20, 112, lab, 18, WHITE), (x0 + 20, 520, f"t {fm['t']:4.1f} s   s {fm['s']:5.1f} m   d {fm['d']:+.2f} m   v {fm['v']:4.1f} m/s", 15, (200, 215, 240))]
            if done: s_, c_ = verdict(m); items.append((x0 + 20, 550, "결과: " + s_, 18, c_))
            text(img, items)
        text(img, [(24, 22, title, 22, WHITE), (24, 60, "CARLA 국민대 3D 월드 · 같은 시드 · 차량 물리 + 실제 경사·곡선 도로 · 2 배속", 15, (190, 205, 230)),
                   (24, 680, "판정은 학습 환경과 같은 상자 충돌·성공 기준. 인지는 참값 + 가림 규칙 (HiP-AD 검출 미적용)", 13, (170, 185, 210))])
        w.stdin.write(img.tobytes())
    for _ in range(30): w.stdin.write(img.tobytes())


def single(w, title, name, note, step=2):
    m, fs = ep(name)
    for i in range(0, len(fs), step):
        img = np.full((H, W, 3), NAVY, np.uint8); im = cv2.resize(cv2.imread(fs[i]), (1024, 576)); img[96:672, 128:1152] = im
        fm = m["frames"][min(i, len(m["frames"]) - 1)]
        items = [(24, 18, title, 22, WHITE), (24, 56, note, 15, (190, 205, 230)),
                 (150, 110, f"t {fm['t']:4.1f} s   s {fm['s']:5.1f} m   d {fm['d']:+.2f} m   v {fm['v']:4.1f} m/s", 15, WHITE)]
        if fm.get("col"): items.append((150, 138, "CARLA 충돌 센서: 연석·정적 지형 접촉", 15, BAD))
        if i + step >= len(fs): items.append((150, 640, "결과: " + verdict(m)[0], 18, BAD))
        text(img, items); w.stdin.write(img.tobytes())
    for _ in range(30): w.stdin.write(img.tobytes())


def v6():
    w = writer(f"{OUT}/v6_carla_rl.mp4", W, H, 20); P = "ppo+occl+post+rlag_s1"
    card(w, ["CARLA 폐루프 검증 (sim2sim)", "2D 학습 환경에서 학습한 잔차 정책을 국민대 CARLA 3D 월드 차량에 그대로 연결",
             "조향: 경로 곡률 피드포워드 + 조향 이득 보정 · 종방향: 속도 추종 (판단 검증용 이상화)"], 50)
    card(w, ["① 공사 구간 (site 0, 경사 −1.7 %, 시드 20002)", "PID 는 콘 구역으로 그대로 진입 → 충돌, 제안 정책은 감속 후 비켜 통과"])
    pair(w, "① 공사 구간: PID vs 제안 정책", f"base_construction_20002", f"{P}_construction_20002")
    card(w, ["② 가림 보행자 (시드 20000)", "주차 차량 뒤에서 나오는 보행자 — 가림 영역을 고려한 사전 감속"])
    pair(w, "② 가림 보행자: PID vs 제안 정책", f"base_ped_occluded_20000", f"{P}_ped_occluded_20000")
    card(w, ["③ 남은 sim2sim 차이: 실패 사례", "정책이 오른쪽으로 밀려 연석에 바퀴가 걸려 멈춤 → 시간 초과",
             "2D 학습 환경에는 연석이 없음 (차로 밖 1 m 넘어야 이탈) → 다음 단계: 연석·도로 경계를 환경에 추가"])
    single(w, "③ 실패 사례: 보행자 튀어나옴 (시드 20001) — 연석 정지", f"{P}_ped_dart_20001", "4 배속 · 장애물과 충돌은 없지만 도로 가장자리 연석에 걸려 진행 불가")
    w.stdin.close(); w.wait()


def v7():
    d = os.path.join(V, "drive13"); m = json.load(open(os.path.join(d, "meta.json"))); fs = sorted(glob.glob(os.path.join(d, "0*.jpg")))
    tx, ty = np.array(m["traj"][0]), np.array(m["traj"][1]); x0, x1, y0, y1 = tx.min(), tx.max(), ty.min(), ty.max()
    sc = 260 / max(x1 - x0, y1 - y0); ox, oy = W - 300, 30
    P = lambda x, y: (int(ox + 10 + (x - x0) * sc), int(oy + 10 + (y - y0) * sc))
    w = writer(f"{OUT}/v7_carla_drive.mp4", W, H, m["fps"])
    for f, fm in zip(fs, m["frames"]):
        img = cv2.imread(f); ov = img.copy(); cv2.rectangle(ov, (ox, oy), (ox + 280, oy + 280), NAVY, -1); img = cv2.addWeighted(ov, 0.75, img, 0.25, 0)
        cv2.polylines(img, [np.array([P(x, y) for x, y in zip(tx, ty)], np.int32)], False, (200, 170, 120), 2, cv2.LINE_AA)
        cv2.circle(img, P(fm["x"], fm["y"]), 7, (60, 60, 255), -1, cv2.LINE_AA)
        ov = img.copy(); cv2.rectangle(ov, (0, 0), (760, 92), NAVY, -1); img = cv2.addWeighted(ov, 0.8, img, 0.2, 0)
        text(img, [(20, 14, "S7: HiP-AD 지도 + Autoware 로 국민대 CARLA 월드 자율주행 (정방향 r5 → r7a)", 18, WHITE),
                   (20, 44, f"경과 {fm['t']:5.1f} s · 속도 {fm['v']:.1f} m/s · 차로 중심 편차 {fm['ld']:+.2f} m · {m['speed']:.0f} 배속 (기록 자세 재생)", 15, (200, 215, 240))])
        w.stdin.write(img.tobytes())
    w.stdin.close(); w.wait()


if __name__ == "__main__":
    k = sys.argv[1] if len(sys.argv) > 1 else "all"
    if k in ("v6", "all"): v6()
    if k in ("v7", "all"): v7()
