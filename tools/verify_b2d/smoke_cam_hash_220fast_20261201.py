# 수정(2026-12-01): 새 파일 — 220 단계 하네스 개선 스모크(사전 등록 docs/b2d_agent_fix_20261130.md §7.2): 정책 카메라 6 대 영상이 같은지 + 틱 시간.
#   CARLA 서버 하나(이미 떠 있음)에 접속해 동기 모드 20 Hz, 정해진 마을·날씨·스폰 지점에 자차를 물리 끄고 세운 뒤(NPC 없음),
#   에이전트와 같은 카메라 6 대(hipad_b2d_agent.sensors() 의 값과 leaderboard agent_wrapper 와 같은 속성)를 단다.
#   --variant base : + BEV 512² 카메라(원 하네스), fast : BEV 없음(220 하네스). 관전 뷰는 leaderboard 처럼 매 틱 자차 위 70 m.
#   예열 WARM 틱 뒤 N 틱 동안 각 카메라 raw 바이트 sha256 과, 정해진 3 틱(첫·가운데·끝)의 영상(npy)을 저장한다.
#   비교는 --compare: base 두 번(반복 결정성) 과 base 대 fast. 판정:
#     base1 == base2 비트 동일이면 → fast 도 base1 과 비트 동일해야 통과.
#     아니면(렌더링 비결정) → 3 틱 영상의 화소 평균 절대차 d(base1, fast) ≤ d(base1, base2) 이고 최대 절대차도 같은 조건이면 통과(같은 잡음 수준).
import argparse, hashlib, json, os, queue, sys, time
import numpy as np

R = "/home1/irteam/data-vol1/src/HiP-AD_refactor"
for p in (f"{R}/bench2drive/leaderboard/team_code", f"{R}/bench2drive/leaderboard", f"{R}/bench2drive/scenario_runner",
          "/home1/irteam/data-vol1/carla/pylib_cp310", "/home1/irteam/data-vol1/carla/CARLA_0.9.15/PythonAPI/carla", R):
    if p not in sys.path:
        sys.path.insert(0, p)


def cam_specs(variant):
    os.environ.setdefault("IS_BENCH2DRIVE", "True"); os.environ.setdefault("PLANNER_TYPE", "traj")
    import hipad_b2d_agent as HB
    cls = [c for c in vars(HB).values() if isinstance(c, type) and "sensors" in vars(c)][0]
    sp = [s for s in cls.sensors(object.__new__(cls)) if s["type"] == "sensor.camera.rgb"]
    if variant == "fast":
        sp = [s for s in sp if s["id"] != "bev"]
    return sp


def run(a):
    import carla
    cl = carla.Client("127.0.0.1", a.port); cl.set_timeout(300.0)
    world = cl.load_world(a.town)
    st = world.get_settings(); st.synchronous_mode = True; st.fixed_delta_seconds = 0.05; st.deterministic_ragdolls = True
    world.apply_settings(st)
    world.set_weather(carla.WeatherParameters.ClearNoon)
    bpl = world.get_blueprint_library()
    sp = sorted(world.get_map().get_spawn_points(), key=lambda t: (round(t.location.x, 1), round(t.location.y, 1)))[a.spawn_index]
    ego = world.spawn_actor(bpl.find("vehicle.lincoln.mkz_2020"), sp)
    ego.set_simulate_physics(False)
    specs = cam_specs(a.variant)
    qs, actors = {}, []
    for s in specs:
        bp = bpl.find("sensor.camera.rgb")
        for k, v in (("image_size_x", s["width"]), ("image_size_y", s["height"]), ("fov", s["fov"])):
            bp.set_attribute(k, str(v))
        tf = carla.Transform(carla.Location(x=s["x"], y=s["y"], z=s["z"]), carla.Rotation(pitch=s["pitch"], roll=s["roll"], yaw=s["yaw"]))
        act = world.spawn_actor(bp, tf, ego); q = queue.Queue(); act.listen(q.put); qs[s["id"]] = q; actors.append(act)
    spec = world.get_spectator()
    hashes = {s["id"]: [] for s in specs}; dts = []
    keep = {a.warm, a.warm + a.n // 2, a.warm + a.n - 1}
    os.makedirs(a.out, exist_ok=True)
    try:
        for t in range(a.warm + a.n):
            et = ego.get_transform()
            spec.set_transform(carla.Transform(et.location + carla.Location(z=70), carla.Rotation(pitch=-90)))   # leaderboard scenario_manager 와 같음
            t0 = time.time(); fr = world.tick();
            imgs = {}
            for cid, q in qs.items():
                while True:
                    im = q.get(timeout=120)
                    if im.frame == fr:
                        break
                imgs[cid] = im
            dts.append(time.time() - t0)
            if t >= a.warm:
                for cid, im in imgs.items():
                    if cid == "bev":
                        continue
                    raw = bytes(im.raw_data)
                    hashes[cid].append(hashlib.sha256(raw).hexdigest())
                    if t in keep:
                        np.save(f"{a.out}/{cid}_{t}.npy", np.frombuffer(raw, np.uint8).reshape(im.height, im.width, 4))
    finally:
        for act in actors:
            act.stop(); act.destroy()
        ego.destroy()
        st.synchronous_mode = False; st.fixed_delta_seconds = None; world.apply_settings(st)
    hashes.pop("bev", None)
    res = dict(variant=a.variant, town=a.town, spawn_index=a.spawn_index, warm=a.warm, n=a.n, port=a.port,
               tick_s_mean=float(np.mean(dts[a.warm:])), tick_s_median=float(np.median(dts[a.warm:])), hashes=hashes, keep=sorted(keep))
    json.dump(res, open(f"{a.out}/result.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "hashes"}))


def compare(a):
    b1, b2, f = (json.load(open(f"{d}/result.json")) for d in (a.base1, a.base2, a.fast))
    cams = sorted(b1["hashes"])
    assert cams == sorted(f["hashes"]) == sorted(b2["hashes"]) and len(cams) == 6, cams
    det = all(b1["hashes"][c] == b2["hashes"][c] for c in cams)
    same_fast = all(b1["hashes"][c] == f["hashes"][c] for c in cams)
    def dif(x, y):
        m, mx = [], 0
        for c in cams:
            for t in b1["keep"]:
                u = np.load(f"{x}/{c}_{t}.npy")[..., :3].astype(np.int16); v = np.load(f"{y}/{c}_{t}.npy")[..., :3].astype(np.int16)
                e = np.abs(u - v); m.append(float(e.mean())); mx = max(mx, int(e.max()))
        return float(np.mean(m)), mx
    d_rep, d_fast = dif(a.base1, a.base2), dif(a.base1, a.fast)
    if det:
        ok = same_fast; why = "반복 비트 동일 → fast 도 비트 동일해야 함"
    else:
        ok = d_fast[0] <= d_rep[0] and d_fast[1] <= d_rep[1]; why = "반복이 비트 동일 아님 → fast 차이 ≤ 반복 차이(평균·최대)"
    res = dict(pass_=bool(ok), rule=why, base_repeat_bit_identical=det, fast_bit_identical_to_base=same_fast,
               diff_base_repeat=d_rep, diff_base_fast=d_fast, tick_s=dict(base1=b1["tick_s_mean"], base2=b2["tick_s_mean"], fast=f["tick_s_mean"]),
               speedup_tick=(b1["tick_s_mean"] + b2["tick_s_mean"]) / 2 / f["tick_s_mean"])
    json.dump(res, open(a.result, "w"), indent=1)
    print(json.dumps(res, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["base", "fast"])
    ap.add_argument("--port", type=int); ap.add_argument("--town", default="Town12")
    ap.add_argument("--spawn_index", type=int, default=0)
    ap.add_argument("--warm", type=int, default=20); ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--base1"); ap.add_argument("--base2"); ap.add_argument("--fast"); ap.add_argument("--result")
    a = ap.parse_args()
    if a.compare:
        sys.exit(compare(a))
    run(a)
