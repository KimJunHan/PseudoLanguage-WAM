#!/usr/bin/env python3
"""CARLA 자유 시점 조작 창 (tkinter). 이 작은 창에 포커스를 두고 키로 CARLA spectator(CARLA 창의 시점)를 움직인다.
  W/S, ↑/↓   앞/뒤 (수평)            A/D, ←/→   왼쪽/오른쪽
  Q/E        아래/위                  마우스 드래그  고개 돌리기(yaw)·숙이기(pitch)   J/L·I/K 도 같음
  Shift      빠르게(×5)               휠          기본 속도 조절 (2~200 m/s, 처음 25, FREECAM_SPEED=)
  F          ego 따라가기 ↔ 자유 시점 전환 (자유 시점 동안 ros/view_director.py 는 spectator 를 건드리지 않음)
  G          ego 바로 위로 이동        T          위에서 내려다보기(pitch −90)
  python scripts/carla_freecam.py [--host localhost --port 2100]"""
import argparse, math, os, time, tkinter as tk
import carla
FLAG = "/tmp/sv_freecam"
ap = argparse.ArgumentParser(); ap.add_argument("--host", default=os.environ.get("CARLA_HOST", "localhost")); ap.add_argument("--port", type=int, default=int(os.environ.get("CARLA_PORT", 2000)))
a = ap.parse_args()
cl = carla.Client(a.host, a.port); cl.set_timeout(20.0); w = cl.get_world(); spec = w.get_spectator()
t0 = spec.get_transform(); P = [t0.location.x, t0.location.y, t0.location.z, t0.rotation.pitch, t0.rotation.yaw]
keys, st = set(), dict(free=True, speed=float(os.environ.get("FREECAM_SPEED", 25.0)), drag=None, last=time.time())   # m/s (전엔 8: 교내가 넓어 느림)
open(FLAG, "w").write(str(os.getpid()))
root = tk.Tk(); root.title("CARLA 시점 조작 (WASD/화살표)"); root.geometry("420x210"); root.attributes("-topmost", True)
lab = tk.Label(root, justify="left", font=("Monospace", 10), anchor="nw"); lab.pack(fill="both", expand=True, padx=8, pady=6)
def ego():
    vs = [v for v in w.get_actors().filter("vehicle.*") if v.attributes.get("role_name") in ("ego_vehicle", "hero")]
    return vs[0] if vs else None
def toggle_free():
    st["free"] = not st["free"]
    if st["free"]:
        t = spec.get_transform(); P[:] = [t.location.x, t.location.y, t.location.z, t.rotation.pitch, t.rotation.yaw]; open(FLAG, "w").write(str(os.getpid()))
    elif os.path.exists(FLAG): os.remove(FLAG)
def down(e):
    k = e.keysym.lower()
    if k == "f": toggle_free(); return
    if k == "g" and st["free"]:
        v = ego()
        if v: L = v.get_transform().location; P[:3] = [L.x, L.y, L.z + 40]; P[3] = -90
        return
    if k == "t": P[3] = -90; return
    keys.add(k)
def up(e): keys.discard(e.keysym.lower())
def press(e): st["drag"] = (e.x, e.y)
def motion(e):
    if st["drag"] and st["free"]:
        dx, dy = e.x - st["drag"][0], e.y - st["drag"][1]; st["drag"] = (e.x, e.y)
        P[4] += dx * 0.3; P[3] = max(-90, min(89, P[3] - dy * 0.3))
def wheel(e, d=None):
    d = d if d is not None else (1 if e.delta > 0 else -1); st["speed"] = max(2.0, min(200.0, st["speed"] * (1.25 if d > 0 else 0.8)))
root.bind("<KeyPress>", down); root.bind("<KeyRelease>", up); root.bind("<ButtonPress-1>", press); root.bind("<B1-Motion>", motion)
root.bind("<ButtonRelease-1>", lambda e: st.update(drag=None)); root.bind("<MouseWheel>", wheel)
root.bind("<Button-4>", lambda e: wheel(e, 1)); root.bind("<Button-5>", lambda e: wheel(e, -1))
root.bind("<FocusOut>", lambda e: keys.clear())
def step():
    now = time.time(); dt = min(0.1, now - st["last"]); st["last"] = now
    if st["free"]:
        on = lambda *ks: any(k in keys for k in ks)
        v = st["speed"] * (5 if on("shift_l", "shift_r") else 1) * dt
        f = (on("w", "up") - on("s", "down")); r = (on("d", "right") - on("a", "left")); u = (on("e") - on("q"))
        yaw = math.radians(P[4])
        P[0] += v * (f * math.cos(yaw) - r * math.sin(yaw)); P[1] += v * (f * math.sin(yaw) + r * math.cos(yaw)); P[2] += v * u
        P[4] += 60 * dt * (on("l") - on("j")); P[3] = max(-90, min(89, P[3] + 45 * dt * (on("i") - on("k"))))
        try: spec.set_transform(carla.Transform(carla.Location(*P[:3]), carla.Rotation(pitch=P[3], yaw=P[4])))
        except RuntimeError: pass
    lab.config(text=f"모드: {'자유 시점' if st['free'] else 'ego 따라가기'}   (F 전환)\n"
                    f"위치 ({P[0]:.1f}, {P[1]:.1f}, {P[2]:.1f})  pitch {P[3]:.0f}° yaw {P[4] % 360:.0f}°\n"
                    f"속도 {st['speed']:.1f} m/s (휠 조절, Shift ×5)\n\n"
                    "W/S ↑/↓ 앞뒤   A/D ←/→ 좌우   Q/E 아래/위\n마우스 드래그·J/L/I/K 방향   G ego 위로   T 내려다보기\n"
                    "※ 이 창을 클릭해 포커스를 둔 상태에서 조작")
    root.after(33, step)
def close():
    if os.path.exists(FLAG): os.remove(FLAG)
    root.destroy()
root.protocol("WM_DELETE_WINDOW", close); root.after(33, step)
try: root.mainloop()
finally:
    if os.path.exists(FLAG): os.remove(FLAG)
