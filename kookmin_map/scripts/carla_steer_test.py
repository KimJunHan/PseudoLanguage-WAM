"""CARLA 차량 모델별 조향 응답(언더스티어) 측정: 넓은 직선 시험로(수제 xodr)에서 속도를 맞춘 뒤 일정 조향을 주고
요레이트로 유효 회전반경 R_eff 를 구해 기구학 반경 R_kin = L/tan(δ_wheel) 과 비교한다 (gain = R_kin/R_eff, 1 이면 이상적).
    python scripts/carla_steer_test.py [--port 2100] [--models a,b,c] [--speeds 2.5,4.2]
Autoware/interface 를 내린 뒤 실행 (월드를 시험로로 바꾼다).
"""
import argparse, math
import carla

ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=2100)
ap.add_argument("--models", default="vehicle.toyota.prius,vehicle.mercedes.coupe_2020,vehicle.lincoln.mkz_2020,vehicle.tesla.model3,vehicle.audi.tt,vehicle.nissan.patrol_2021")
ap.add_argument("--speeds", default="2.5,4.2"); ap.add_argument("--steer", type=float, default=0.10); a = ap.parse_args()
LANES, LW, LEN = 6, 3.5, 600.0
lanes_r = "".join(f'<lane id="{-i}" type="driving" level="false"><link/><width sOffset="0" a="{LW}" b="0" c="0" d="0"/></lane>' for i in range(1, LANES + 1))
lanes_l = "".join(f'<lane id="{i}" type="driving" level="false"><link/><width sOffset="0" a="{LW}" b="0" c="0" d="0"/></lane>' for i in range(LANES, 0, -1))
xodr = f'''<?xml version="1.0"?><OpenDRIVE><header revMajor="1" revMinor="4" name="track" version="1" north="0" south="0" east="0" west="0"/>
<road name="track" length="{LEN}" id="1" junction="-1"><link/><planView><geometry s="0" x="0" y="0" hdg="0" length="{LEN}"><line/></geometry></planView>
<elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile><lateralProfile/>
<lanes><laneSection s="0"><left>{lanes_l}</left><center><lane id="0" type="none" level="false"><link/></lane></center><right>{lanes_r}</right></laneSection></lanes></road></OpenDRIVE>'''
c = carla.Client("localhost", a.port); c.set_timeout(60.0)
w = c.generate_opendrive_world(xodr, carla.OpendriveGenerationParameters(vertex_distance=1.0, max_road_length=50.0, wall_height=0.0, additional_width=0.0, smooth_junctions=True, enable_mesh_visibility=True))
st = w.get_settings(); st.synchronous_mode = True; st.fixed_delta_seconds = 0.05; w.apply_settings(st); w.tick()
bl = w.get_blueprint_library()
print("%-30s %5s %6s %6s %6s %7s %7s %5s" % ("model", "v", "wheel°", "ω", "R_eff", "R_kin", "wb", "gain"))
for mi, model in enumerate(a.models.split(",")):
    bp = bl.find(model) if bl.filter(model) else None
    if bp is None: print(model, "not found"); continue
    for si, sp_t in enumerate(float(s) for s in a.speeds.split(",")):
        y0 = 0.0; v = w.try_spawn_actor(bp, carla.Transform(carla.Location(x=20.0, y=y0, z=0.3), carla.Rotation(yaw=0)))
        if v is None: print(model, "spawn failed"); continue
        pc = v.get_physics_control(); ws = pc.wheels; wb = (ws[0].position - ws[2].position).length() / 100.0
        thr = 0.3
        for i in range(400):                       # 속도 맞추기 (P 제어), 최대 20 s
            vel = v.get_velocity(); sp = math.hypot(vel.x, vel.y); thr = max(0.0, min(1.0, thr + 0.02 * (sp_t - sp)))
            v.apply_control(carla.VehicleControl(throttle=thr, steer=0.0)); w.tick()
            if i > 60 and abs(sp - sp_t) < 0.1: break
        samples = []
        for i in range(70):                        # 조향 3.5 s (첫 1 s 는 과도 구간 제외)
            vel = v.get_velocity(); sp = math.hypot(vel.x, vel.y); thr = max(0.0, min(1.0, thr + 0.02 * (sp_t - sp)))
            v.apply_control(carla.VehicleControl(throttle=thr, steer=a.steer)); w.tick()
            if i >= 20: samples.append((sp, math.radians(v.get_transform().rotation.yaw), v.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel)))
        dyaw = (samples[-1][1] - samples[0][1] + math.pi) % (2 * math.pi) - math.pi; dt = (len(samples) - 1) * 0.05
        spm = sum(s[0] for s in samples) / len(samples); om = abs(dyaw) / dt; fl = sum(abs(s[2]) for s in samples) / len(samples)
        R_eff = spm / om if om > 1e-6 else float("inf"); R_kin = wb / math.tan(math.radians(fl)) if fl > 0.01 else float("inf")
        print("%-30s %5.2f %6.1f %6.3f %7.1f %7.1f %5.2f %5.2f" % (model, spm, fl, om, R_eff, R_kin, wb, R_kin / R_eff if R_eff < 1e9 else 0), flush=True)
        v.destroy(); w.tick()
