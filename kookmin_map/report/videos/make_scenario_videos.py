"""발표용 시나리오 영상 (2D 학습 환경 위에서 본 모습, 학습된 정책 그대로): 컨테이너 안에서  python3 report/videos/make_scenario_videos.py [v4|v5|all]
v4_scenarios_2d.mp4 : 8 종 시나리오 — 같은 시드에서 PID 기본 제어기(위) vs 제안 occl+rlag(아래), 2 배속
v5_post_deadlock.mp4: 공사 구간 — occl+rlag (대향차와 서로 멈추는 교착) vs +post (통과 폭 관측 + 교착 벌점), 통과 폭 F 표시"""
import sys, math, subprocess, numpy as np, cv2
sys.path.insert(0, "/workspace/sv/rl")
from scenario_env import ScenarioEnv, LW, EGO_L, EGO_W, DT
from stable_baselines3 import PPO
from PIL import Image, ImageDraw, ImageFont
OUT = "/workspace/sv/report/videos"; FONT = "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf"; F = {s: ImageFont.truetype(FONT, s) for s in (13, 15, 18, 22)}
RL = "/workspace/sv/rl/runs_v6"; KW_R = dict(cost_v="rss", cost_scale={"construction": 0.1, "construction_closure": 0.1})
KN = [("ped_occluded", "가림 보행자"), ("bike_occluded", "가림 자전거"), ("scooter_cutin", "킥보드 끼어들기"), ("ped_dart", "보행자 튀어나옴"),
      ("moto_cross", "오토바이 횡단"), ("construction", "공사 구간"), ("construction_closure", "차로 폐쇄"), ("parked_clear", "주차 차량 통과")]
COL = {"vru": (60, 60, 230), "cone": (0, 140, 255), "car": (150, 150, 150)}   # BGR


def text(img, items):
    im = Image.fromarray(img[:, :, ::-1]); d = ImageDraw.Draw(im)
    for x, y, s, sz, c in items: d.text((x, y), s, font=F[sz], fill=c)
    img[:] = np.asarray(im)[:, :, ::-1]


def writer(path, w, h, fps):
    return subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-preset", "medium", "-movflags", "+faststart", path], stdin=subprocess.PIPE)


def rollout(model, kw, kind, seed, tmax=60.0):
    """에피소드를 돌며 매 스텝 그림 상태를 기록 → (states, 결과 문자열)"""
    env = ScenarioEnv(kinds=[kind], reward_v=6, **kw); o, _ = env.reset(seed=seed, options={"kind": kind}); S = []; done = False
    while not done:
        vis = set(id(x) for x in env._detect())
        S.append(dict(t=env.t, x=env.x, y=env.y, h=env.h, v=env.v, yref=env.y_ref, go=env.go,
                      objs=[(o_.x, o_.y, o_.h, o_.l, o_.w, o_.cls, o_.role, o_.occluder, id(o_) in vis) for o_ in env.objs],
                      cor=env._corridor(env._detect()) if kw.get("post") else None))
        a = np.zeros(3, np.float32) if model is None else model.predict(o, deterministic=True)[0]
        o, r, te, tr, _ = env.step(a); done = te or tr or env.t > tmax
    inf = env.episode_info(env._success() if te else False)
    res = "성공" if inf["success"] else ("충돌" if env.collided else ("시간 초과 (교착)" if (tr or env.t > env.t_limit) else "실패 (TTC < 1 s)"))
    return S, res, inf


def draw(st, w, h, x0, span=60.0, label="", res=None):
    """ego 기준 [-12, span-12] m 창, 도로: 오른쪽 차로(ego) + 대향 차로 + 갓길"""
    p = np.full((h, w, 3), 235, np.uint8); s = w / span; ymin, ymax = -LW / 2 - 2.5, 1.5 * LW + 2.8; sy = h / (ymax - ymin)
    X = lambda x: int((x - x0) * s); Y = lambda y: int(h - (y - ymin) * sy)
    cv2.rectangle(p, (0, Y(1.5 * LW)), (w, Y(-LW / 2)), (95, 95, 95), -1)
    for yl, c, dash in ((LW / 2, (0, 200, 255), True), (-LW / 2, (255, 255, 255), False), (1.5 * LW, (255, 255, 255), False)):
        for xx in np.arange(math.floor(x0 / 6) * 6, x0 + span, 6.0 if dash else 0.5):
            cv2.line(p, (X(xx), Y(yl)), (X(xx + (3.0 if dash else 0.5)), Y(yl)), c, 2)
    if st.get("cor"):
        lo, hi = st["cor"]; ov = p.copy(); cv2.rectangle(ov, (X(st["x"]), Y(hi)), (X(st["x"] + 25), Y(lo)), (120, 220, 120), -1); p[:] = cv2.addWeighted(ov, 0.45, p, 0.55, 0)
    def box(x, y, hh, l, ww, col, fill=True):
        c, sn = math.cos(hh), math.sin(hh); pts = np.array([[x + c * dx - sn * dy, y + sn * dx + c * dy] for dx, dy in ((l / 2, ww / 2), (l / 2, -ww / 2), (-l / 2, -ww / 2), (-l / 2, ww / 2))])
        q = np.array([[X(a), Y(b)] for a, b in pts], np.int32)
        cv2.fillPoly(p, [q], col) if fill else cv2.polylines(p, [q], True, col, 2, cv2.LINE_AA)
    for (x, y, hh, l, ww, cls, role, occ, vis) in st["objs"]:
        col = (40, 40, 40) if role == "oncoming" else COL.get(cls, (150, 150, 150))
        if role == "worker": col = (0, 200, 255)
        box(x, y, hh, l, ww, col if vis else tuple(int(0.4 * c_ + 0.6 * 200) for c_ in col), True)
        if not vis and cls == "vru": box(x, y, hh, l, ww, (60, 60, 230), False)
    box(st["x"], st["y"], st["h"], EGO_L, EGO_W, (100, 56, 31)); cv2.line(p, (X(st["x"]), Y(st["yref"])), (X(st["x"] + 12), Y(st["yref"])), (100, 56, 31), 1, cv2.LINE_AA)
    items = [(6, 4, label, 15, (20, 20, 20)), (w - 150, 4, f"t {st['t']:4.1f} s  v {st['v'] * 3.6:4.0f} km/h", 13, (20, 20, 20))]
    if res: items.append((w // 2 - 60, h // 2 - 12, res, 22, (0, 130, 0) if res == "성공" else (200, 0, 0)))
    text(p, items); return p


def v4():
    m = PPO.load(f"{RL}/ppo+occl+rlag_s0/model", device="cpu"); kwm = dict(occl=True, **KW_R)
    pw = writer(f"{OUT}/v4_scenarios_2d.mp4", 1280, 720, 20)
    for kind, kn in KN:
        best = None
        for seed in range(10000, 10040):            # 제안 정책이 성공하고 기본 제어기는 실패하는 시드 (없으면 둘 다 성공)
            Sb, rb, _ = rollout(None, {}, kind, seed); Sm, rm, _ = rollout(m, kwm, kind, seed)
            sc = (rm == "성공") * 2 + (rb != "성공")
            if best is None or sc > best[0]: best = (sc, seed, Sb, rb, Sm, rm)
            if sc == 3: break
        _, seed, Sb, rb, Sm, rm = best; n = max(len(Sb), len(Sm)); hp = 300
        for k in range(0, n + 20):
            fr = np.full((720, 1280, 3), 250, np.uint8); fr[:60] = (100, 56, 31)
            for row, (S, r, lab) in enumerate(((Sb, rb, "PID 기본 제어기 (HiP-AD 대역)"), (Sm, rm, "잔차 PPO + occl + rlag (제안)"))):
                st = S[min(k, len(S) - 1)]; done = k >= len(S) - 1
                fr[70 + row * (hp + 10):70 + row * (hp + 10) + hp] = draw(st, 1280, hp, st["x"] - 12, label=lab, res=r if done else None)
            text(fr, [(16, 10, f"{kn}  ({kind}, seed {seed})", 22, (255, 255, 255)),
                      (760, 8, "■ ego", 13, (140, 170, 255)), (815, 8, "■ 보행자·이륜차", 13, (255, 110, 110)), (935, 8, "■ 콘", 13, (255, 160, 40)), (985, 8, "■ 주차·대향차", 13, (200, 200, 200)), (1090, 8, "흐린 상자 = 가려짐", 13, (220, 230, 255)), (760, 32, "가는 선 = 목표 횡오프셋 y_ref · 2 배속", 13, (220, 230, 255))])
            pw.stdin.write(fr.tobytes())
        print(kind, seed, rb, rm, flush=True)
    pw.stdin.close(); pw.wait()


def v5():
    ma = PPO.load(f"{RL}/ppo+occl+rlag_s0/model", device="cpu"); mb = PPO.load(f"{RL}/ppo+occl+post+rlag_s1/model", device="cpu")
    pick = None
    for seed in range(10000, 10060):
        Sa, ra, _ = rollout(ma, dict(occl=True, **KW_R), "construction", seed)
        if ra != "시간 초과 (교착)": continue
        Sb, rb, _ = rollout(mb, dict(occl=True, post=True, **KW_R), "construction", seed)
        if rb == "성공": pick = (seed, Sa, ra, Sb, rb); break
    seed, Sa, ra, Sb, rb = pick; n = max(len(Sb), min(len(Sa), 300)); pw = writer(f"{OUT}/v5_post_deadlock.mp4", 1280, 720, 20); hp = 300
    for k in range(0, n + 30):
        fr = np.full((720, 1280, 3), 250, np.uint8); fr[:60] = (100, 56, 31)
        for row, (S, r, lab) in enumerate(((Sa, ra, "occl+rlag: 대향 차로 진입 후 대향차도 ego 도 멈춤"), (Sb, rb, "+post: 통과 폭 F(녹색) 관측 + 멈춤 벌점 → 틈으로 통과"))):
            st = S[min(k, len(S) - 1)]; done = k >= len(S) - 1 or (k >= 299 and r.startswith("시간"))
            fr[70 + row * (hp + 10):70 + row * (hp + 10) + hp] = draw(st, 1280, hp, st["x"] - 15, span=70, label=lab, res=r if done else None)
        text(fr, [(16, 10, f"공사 구간 교착과 진입 이후 보강 (seed {seed})", 22, (255, 255, 255)),
                  (760, 8, "■ ego", 13, (140, 170, 255)), (815, 8, "■ 콘", 13, (255, 160, 40)), (865, 8, "■ 대향차", 13, (200, 200, 200)), (940, 8, "■ 통과 가능 폭 F", 13, (130, 220, 130)), (760, 32, "2 배속 · 위 영상 30 s 이후 생략", 13, (220, 230, 255))])
        pw.stdin.write(fr.tobytes())
    pw.stdin.close(); pw.wait(); print("v5 seed", seed, ra, rb)


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "all"
    if w in ("v4", "all"): v4()
    if w in ("v5", "all"): v5()
