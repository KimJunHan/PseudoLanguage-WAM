#!/usr/bin/env python3
"""CARLA 에 국민대 3D 월드(OpenDRIVE + 지형·주차장 판)만 올리고 끝냄 (Autoware 없이 실험 스크립트 돌릴 때).
LOAD_WORLD_SV (scripts/patch_carla_interface.py) 재사용, 비동기 모드·맑은 날씨로 둠.
  python3 scripts/load_kookmin_world.py [--map /root/autoware_data/maps/Kookmin_carla_3d] [--port 2100]"""
import argparse, os, re, time
import carla
ap = argparse.ArgumentParser(); ap.add_argument("--host", default="localhost"); ap.add_argument("--port", type=int, default=2100)
ap.add_argument("--map", default="/root/autoware_data/maps/Kookmin_carla_3d"); a = ap.parse_args()
client = carla.Client(a.host, a.port); client.set_timeout(300.0)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "patch_carla_interface.py")).read()
g = dict(carla=carla, os=os); exec(re.search(r"LOAD_WORLD_SV = '''(.*?)'''", src, re.S).group(1), g)
os.environ.setdefault("AW_WALL_H", "0.0")
os.environ["AW_CARLA_XODR"] = os.path.join(a.map, "carla_map.xodr")
pj = os.path.join(a.map, "carla_props.json")
if os.path.exists(pj): os.environ["AW_CARLA_PROPS"] = pj
t0 = time.time(); g["_sv_load_world"](client, "")
w = client.get_world(); s = w.get_settings(); s.synchronous_mode = False; s.fixed_delta_seconds = None; w.apply_settings(s)
w.set_weather(carla.WeatherParameters.ClearNoon)
print(f"world loaded {time.time() - t0:.0f}s  props {len(w.get_actors().filter('static.prop.*'))}  spawn points {len(w.get_map().get_spawn_points())}")
