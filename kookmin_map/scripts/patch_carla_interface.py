"""autoware_carla_interface 의 조향 처리를 Bench2Drive 와 같게 바꾼 사본을 만든다 (DRIVE 모드용, 설치본은 그대로).

설치본(carla_ros.py control_callback)은 actuation steer_cmd 를
  1) 1차 지연 필터(tau = 0.2 s)에 통과시키고
  2) steering_curve 로 max_steer_ratio 를 곱하는데, 이때 속력 대신 world x 속도 성분 |vel.x| 를 쓴다
     (→ 같은 명령이라도 진행 방향에 따라 조향 크기가 달라진다).
HiP-AD/B2D 의 PID 는 CARLA VehicleControl.steer 를 즉시·그대로 적용하는 환경에서 튜닝됐다. 지연 + 적분항(KI)이
겹치면 회전이 늦게 크게 돌다가 과조향해 옆 차선을 침범한다. 사본에서는 환경변수로
  AW_STEER_TAU (기본 0.2, DRIVE 모드 0)  — 필터 시정수
  AW_STEER_RAW (기본 0, DRIVE 모드 1)    — 1 이면 max_steer_ratio 곱하지 않음
을 고를 수 있게 한다.
기어: gear_cmd 구독 → VehicleControl.reverse, GearReport 도 실제 기어로 (설치본은 후진 미지원, 2026-11-24).
  후진 throttle 은 AW_REV_GAIN(기본 3) 배 — 같은 throttle 로 후진은 거의 움직이지 않음.
조향 보고(SteeringReport)는 FL 바퀴 각 하나 대신 FL·FR 평균 (Ackermann: 큰 조향에서 안쪽 바퀴가 ~20% 더 꺾여
  명령과 0.1 rad 이상 어긋나면 PID 종방향이 '조향 수렴 대기'로 출발하지 않음 — 주차 후진에서 정지, 2026-11-24). run_autoware.sh 가 PYTHONPATH 앞에 사본 경로를 넣어 사용한다.

carla_autoware.py 도 고친다 (사용자 지도, 예: 국민대):
  AW_CARLA_XODR=<file.xodr>   — carla_map 대신 OpenDRIVE 파일로 generate_opendrive_world (CARLA standalone 모드)
  AW_CARLA_PROPS=<file.json>  — 그 뒤 정육면체 건물(sonata/map/tools/make_carla_buildings.py 출력)을 배치
  AW_TM_VEHICLES=<n>          — Traffic Manager NPC 차량 수 (기본 30)

  python scripts/patch_carla_interface.py [out_dir]   → <out_dir>/autoware_carla_interface
"""
import pathlib
import shutil
import sys

import autoware_carla_interface as pkg

SRC = pathlib.Path(pkg.__file__).parent
PATCHES = [
    # sv patch: 기어. 설치본은 gear_cmd 를 구독하지 않고 늘 DRIVE 를 보고 → 후진(주차 freespace) 명령이 전진으로 실행됨
    ("from autoware_vehicle_msgs.msg import GearReport\n",
     "from autoware_vehicle_msgs.msg import GearReport\nfrom autoware_vehicle_msgs.msg import GearCommand  # sv patch\n"),
    ("        self.sub_vehicle_initialpose = self.ros2_node.create_subscription(\n",
     "        self.gear_cmd = GearCommand.DRIVE  # sv patch: 후진 지원\n"
     "        self.sub_gear = self.ros2_node.create_subscription(\n"
     "            GearCommand, \"/control/command/gear_cmd\", lambda m: setattr(self, \"gear_cmd\", m.command), 1\n"
     "        )\n"
     "        self.sub_vehicle_initialpose = self.ros2_node.create_subscription(\n"),
    ("            self.current_control = out_cmd\n",
     "            out_cmd.reverse = self.gear_cmd in (GearCommand.REVERSE, GearCommand.REVERSE_2)  # sv patch\n"
     "            if out_cmd.reverse:  # sv patch: 같은 throttle 로 후진은 거의 안 움직임(조향 끝까지 0.14 → 0.01 m/s)\n"
     "                out_cmd.throttle = min(1.0, out_cmd.throttle * float(os.environ.get(\"AW_REV_GAIN\", \"3.0\")))\n"
     "            self.current_control = out_cmd\n"),
    ("        out_gear_state.report = GearReport.DRIVE\n",
     "        out_gear_state.report = GearReport.REVERSE if self.current_control.reverse else GearReport.DRIVE  # sv patch\n"),
    ("            steer_angle = self.ego_actor.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel)\n",
     "            steer_angle = 0.5 * (self.ego_actor.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel)  # sv patch: 좌우 평균\n"
     "                                 + self.ego_actor.get_wheel_steer_angle(carla.VehicleWheelLocation.FR_Wheel))  # (FL 만 쓰면 큰 조향에서 안쪽 바퀴라 +20%)\n"),
    ("        self.tau = 0.2\n",
     "        self.tau = float(os.environ.get(\"AW_STEER_TAU\", \"0.2\"))  # sv patch\n"),
    ("            out_cmd.steer = self.first_order_steering(-in_cmd.actuation.steer_cmd) * max_steer_ratio\n",
     "            if os.environ.get(\"AW_STEER_RAW\", \"0\") == \"1\":  # sv patch: B2D 처럼 steer 그대로\n"
     "                max_steer_ratio = 1.0\n"
     "            out_cmd.steer = self.first_order_steering(-in_cmd.actuation.steer_cmd) * max_steer_ratio\n"),
    ("        if dt <= 0.0:\n            return self.prev_steer_output\n",
     "        if dt <= 0.0 and self.tau > 0.0:\n            return self.prev_steer_output\n"
     "        if self.tau <= 0.0:  # sv patch: 필터 없음\n"
     "            self.prev_steer_output, self.prev_timestamp = steer_input, self.timestamp\n"
     "            return steer_input\n"),
]


LOAD_WORLD_SV = '''
def _sv_facade(style, floors, n=128):
    """정육면체 한 면(= 한 변 s, floors 개 층)에 입힐 외벽 텍스처.
    kmu: 국민대 건물풍 — 밝은 회백색 석재 벽 + 층마다 청회색 유리 띠창(세로 멀리언).
    other: 주변 일반 건물 — 베이지·벽돌 벽 + 개별 창."""
    t = carla.TextureColor(n, n)
    fh = n / floors
    for x in range(n):
        for y in range(n):
            fy = (y % fh) / fh                         # 층 안에서의 높이 비율 (0 = 위)
            if style == "kmu":
                c = (208, 206, 200)
                if 0.30 < fy < 0.80:
                    c = (150, 155, 160) if x % 16 in (0, 1) else (64, 86, 108)
                elif fy >= 0.94:
                    c = (182, 180, 175)                # 층간 슬래브 선
            else:
                c = (176, 128, 100) if (y // 3 + (x // 6) % 2) % 7 else (160, 115, 90)
                if 0.35 < fy < 0.75 and 3 < x % 21 < 15:
                    c = (58, 66, 74)
            t.set(x, y, carla.Color(c[0], c[1], c[2], 255))
    return t


def _sv_load_world(client, carla_map):
    """sv patch: AW_CARLA_XODR 가 있으면 OpenDRIVE 로 월드 생성 + AW_CARLA_PROPS 건물 배치·외벽 텍스처."""
    import json, math
    xodr = os.environ.get("AW_CARLA_XODR")
    if not xodr:
        client.load_world(carla_map)
        return
    p = carla.OpendriveGenerationParameters(vertex_distance=float(os.environ.get("AW_VERTEX_DIST", "0.5")), max_road_length=50.0,   # 곡선 메시 간격
                                            wall_height=float(os.environ.get("AW_WALL_H", "0.3")),   # 도로 가장자리 연석(NDT 횡방향 구속)
                                            additional_width=float(os.environ.get("AW_ADD_W", "0.0")), smooth_junctions=True,   # 교차로 차선 추가 폭: 0.6 이면 교차로-도로 이음매에 계단
                                            enable_mesh_visibility=True, enable_pedestrian_navigation=True)
    world = client.generate_opendrive_world(open(xodr).read(), p)
    props = os.environ.get("AW_CARLA_PROPS")
    if not props:
        return
    d = json.load(open(props))
    bp = world.get_blueprint_library().find("static.prop.mesh")
    bp.set_attribute("mesh_path", d["mesh"])
    groups = {}                                        # (style, 층수) → 정육면체 오브젝트 이름들
    before = set(world.get_names_of_all_objects())
    ok = 0
    by_b = {}
    for c in d["cubes"]:
        by_b.setdefault(c[5] if len(c) > 5 else -1, []).append(c)
    for bi, cubes in by_b.items():
        style = "kmu" if bi >= 0 and d["buildings"][bi].get("kmu") else "other"
        for s in sorted({round(c[4], 2) for c in cubes}):
            batch = []
            bp.set_attribute("scale", str(s))
            for x, y, z, yaw, s_, *_ in cubes:
                if round(s_, 2) == s:
                    batch.append(carla.command.SpawnActor(bp, carla.Transform(carla.Location(x, y, z),
                                                                              carla.Rotation(yaw=yaw))))
            res = client.apply_batch_sync(batch)
            ok += sum(not r.error for r in res)
            now = set(world.get_names_of_all_objects())
            groups.setdefault((style, max(1, round(s / 3.5))), []).extend(sorted(now - before))
            before = now
    gbp = world.get_blueprint_library().find("static.prop.mesh")      # 바닥판 (tools/add_ground.py): 도로 밖 허공을 메운다
    gbp.set_attribute("mesh_path", d["mesh"])
    ng = 0
    for x, y, z, s in d.get("ground", []):
        gbp.set_attribute("scale", str(s))
        ng += world.spawn_actor(gbp, carla.Transform(carla.Location(x, y, z))) is not None
    nt = 0                                                    # 땅 타일 (make_carla_3d.py): [x, y, 윗면 z, pitch, roll, 크기(, "plane")], 경사에 맞춰 기울인 정육면체 또는 평면
    lbp = world.get_blueprint_library().find("static.prop.mesh"); lbp.set_attribute("mesh_path", "/Engine/BasicShapes/Plane.Plane")
    def _sc(t):                                               # 평면은 8% 겹치고, 기울어 수평 폭이 줄어든 만큼(1/cos) 키워 틈 가림 (0.1 단위로 묶어 배치)
        if (t[6] if len(t) > 6 else "cube") != "plane": return t[5]
        k = 1.08 / max(0.65, abs(math.cos(math.radians(t[3])) * math.cos(math.radians(t[4])))); return round(t[5] * k, 1)   # 너무 키우면 급경사에서 톱니
    for kind, size in sorted({(t[6] if len(t) > 6 else "cube", _sc(t)) for t in d.get("terrain", [])}):
        b_ = lbp if kind == "plane" else gbp; b_.set_attribute("scale", str(size)); tb = []
        for t in d["terrain"]:
            x, y, zt, pitch, roll, _ = t[:6]
            if _sc(t) != size or (t[6] if len(t) > 6 else "cube") != kind: continue
            rot = carla.Rotation(pitch=pitch, yaw=0.0, roll=roll); up = carla.Transform(carla.Location(), rot).get_up_vector(); h_ = 0.0 if kind == "plane" else size / 2
            tb.append(carla.command.SpawnActor(b_, carla.Transform(carla.Location(x - up.x * h_, y - up.y * h_, zt - up.z * h_), rot)))
        for i_ in range(0, len(tb), 1500): nt += sum(not r.error for r in client.apply_batch_sync(tb[i_:i_ + 1500]))   # 한 번에 수천 개면 시간 초과
    if nt: print(f"[sv] terrain tiles {nt}/{len(d['terrain'])}", flush=True)
    pl, pal = d.get("planes", []), d.get("palette", [])          # 색 판 (decorate_carla_3d.py): CARLA SM_Plane(10 m, 색 텍스처 가능) [x, y, z, pitch, yaw, roll, 크기, 색 번호]
    if pl:                                                       # 엔진 Plane/Cube 는 apply_color_texture 가 안 먹음 → 색 번호별로 묶어 생성 후 이름 차집합에 한 번에 칠함
        sbp = world.get_blueprint_library().find("static.prop.mesh"); sbp.set_attribute("mesh_path", "/Game/Carla/Static/Other/SM_Plane.SM_Plane")
        byc = {}
        for q in pl: byc.setdefault(q[7], []).append(q)
        npl = 0
        import time as _t
        for ci, L in sorted(byc.items()):
            c_ = pal[ci]; tx = carla.TextureColor(4, 4)
            for i_ in range(4):
                for j_ in range(4): tx.set(i_, j_, carla.Color(int(c_[0]), int(c_[1]), int(c_[2]), 255))
            t0_ = _t.time(); nn_ = 0
            for k_ in range(0, len(L), 1500):                  # 1500 개씩 생성 → 바로 그 이름들만 칠함 (색 그룹 2.4 만 개를 다 띄운 뒤 한 번에 칠하면 안 칠해졌음)
                b0 = set(world.get_names_of_all_objects()); cmds = []
                for x, y, z, p_, yw_, r_, sz, _ in L[k_:k_ + 1500]:
                    sbp.set_attribute("scale", str(round(sz / 10.0, 4)))
                    cmds.append(carla.command.SpawnActor(sbp, carla.Transform(carla.Location(x, y, z), carla.Rotation(pitch=p_, yaw=yw_, roll=r_))))
                npl += sum(not r.error for r in client.apply_batch_sync(cmds))
                names = sorted(set(world.get_names_of_all_objects()) - b0); nn_ += len(names)
                world.apply_color_texture_to_objects(names, carla.MaterialParameter.Diffuse, tx)
            if len(L) > 500: print(f"[sv]   color {ci} {c_}: planes {len(L)}, named {nn_}, {_t.time() - t0_:.0f}s", flush=True)
        print(f"[sv] colored planes {npl}/{len(pl)}, colors {len(byc)}", flush=True)
    pbp = world.get_blueprint_library().find("static.prop.mesh")
    batch = []
    for mesh, x, y, z, yaw, sc in d.get("props", []):          # 운동장 펜스 등
        pbp.set_attribute("mesh_path", mesh)
        pbp.set_attribute("scale", str(sc))
        batch.append(carla.command.SpawnActor(pbp, carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=yaw))))
    if batch:
        client.apply_batch_sync(batch)
    ngar = 0                                                  # 지하주차장 기둥·벽 (make_carla_garage.py): 기본 재질 정육면체
    gar = d.get("garage", [])
    for s in sorted({round(c[4], 3) for c in gar}):
        bp.set_attribute("scale", str(s))
        res = client.apply_batch_sync([carla.command.SpawnActor(bp, carla.Transform(carla.Location(x, y, z), carla.Rotation(yaw=yaw)))
                                       for x, y, z, yaw, s_ in gar if round(s_, 3) == s])
        ngar += sum(not r.error for r in res)
    for ln_ in d.get("lines", []):                           # 주차선: 영구 디버그 선 (standalone OpenDRIVE 는 노면표시를 그리지 않음), 5번째 값 = 높이(층)
        x1, y1, x2, y2 = ln_[:4]; zl = ln_[4] if len(ln_) > 4 else 0.03
        world.debug.draw_line(carla.Location(x1, y1, zl), carla.Location(x2, y2, zl), thickness=0.06,   # 디버그 선은 자체발광 → 어둡게
                              color=carla.Color(*([int(os.environ.get("AW_LINE_GRAY", "28"))] * 3)), life_time=0.0)
    if gar or d.get("lines"):
        print(f"[sv] garage: blocks {ngar}/{len(gar)}, stall lines {len(d.get('lines', []))}", flush=True)
    for (style, floors), names in groups.items():
        world.apply_color_texture_to_objects(names, carla.MaterialParameter.Diffuse, _sv_facade(style, floors))
    print(f"[sv] {xodr}: buildings {len(d.get('buildings', []))}, cubes {ok}/{len(d['cubes'])}, "
          f"props {len(batch)}, ground slabs {ng}", flush=True)
'''


def main():
    out = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/aw_overlay")
    dst = out / "autoware_carla_interface"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns("__pycache__"))
    f = dst / "carla_ros.py"
    s = f.read_text()
    if "import os\n" not in s:
        s = "import os\n" + s
    for old, new in PATCHES:
        if s.count(old) != 1:
            raise SystemExit(f"패치 대상 문자열을 찾지 못함(Autoware 버전 변경?): {old.strip()[:60]}")
        s = s.replace(old, new)
    f.write_text(s)
    f = dst / "carla_autoware.py"
    s = f.read_text()
    if "import os\n" not in s:
        s = "import os\n" + s
    for old, new in [("        client.load_world(self.carla_map)\n", "        _sv_load_world(client, self.carla_map)  # sv patch\n"),
                     ("            self.vehicle_type, spawn_point, self.agent_role_name, random_location=randomize\n",
                      "            self.vehicle_type, spawn_point, self.agent_role_name, random_location=randomize,\n"
                      "            color=os.environ.get(\"AW_EGO_COLOR\") or None,  # sv patch: ego 색 (소나타 회색 등)\n"),
                     ("            max_vehicles = 30\n",
                      "            max_vehicles = int(os.environ.get(\"AW_TM_VEHICLES\", \"30\"))  # sv patch\n"),
                     ("\ndef main():", LOAD_WORLD_SV + "\n\ndef main():")]:
        if s.count(old) != 1:
            raise SystemExit(f"패치 대상 문자열을 찾지 못함(carla_autoware.py): {old.strip()[:60]}")
        s = s.replace(old, new)
    f.write_text(s)
    print(out)


if __name__ == "__main__":
    main()
