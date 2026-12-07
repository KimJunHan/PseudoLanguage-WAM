# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

A small harness that runs the HiP-AD end-to-end driving model (Bench2Drive checkpoint) as a pure **3D detector** on CARLA camera images, so you can study how changes to the camera rig affect it. Planning and control are stripped out. The experiment compares:
- **Condition A**: cameras are moved, but the model still gets the default calibration. The B2D agent hardcodes `LIDAR2IMG` and similar constants, so this is what it sees in practice.
- **Condition B**: cameras are moved, and the calibration is recomputed with `calib.build(cams)`.

Code comments and docstrings are in Korean.

## Environment / commands

Everything runs inside the `sv` service of `docker-compose.yml` (container `sv-sv-1`, image `sv-hipad-aw:humble`). The Problem 1 sweep and the ROS 2/Autoware work share this one container. Claude runs on the host, so it runs code with `docker compose exec -T sv bash -ic '<cmd>'`. The host `python` has no packages.

```bash
docker compose up -d          # carla (CARLA 0.9.15 server, GPU0) + sv (dev container, GPU1); both restart: unless-stopped
docker compose exec sv bash   # docker/bashrc_sv.sh auto-activates ROS 2 Humble + /opt/autoware + /opt/hipad-venv; cwd /workspace/sv
```
- Mounts: the repo at `/workspace/sv`, `~/hipad_ckpts` at `/opt/HiP-AD/ckpts` (the 1.1GB checkpoint), and `~/nas2` at `/workspace/nas2` (datasets).
- Python 3.10 venv at `/opt/hipad-venv` (`--system-site-packages`, so it also sees `rclpy`, Autoware msgs, and the `carla` 0.9.15 wheel). It has mmcv / mmdet / mmdet3d / torch (CUDA), pyquaternion, and opencv. There is no requirements file, build step, linter, or test framework.
- HiP-AD is at `$HIPAD_ROOT` (`/opt/HiP-AD`). It must contain `projects/configs/hipad_b2d_stage2.py` and `ckpts/hipad_stage2.pth`.
- CARLA is reachable as `carla:2000`. `sweep.py` and `smoke_test.py` take their default `--host`/`--port` from `CARLA_HOST`/`CARLA_PORT`, which compose sets.

```bash
python smoke_test.py --dummy                         # load model + run forward on black images; no CARLA needed
python smoke_test.py --frames 20 --town Town05       # needs a CARLA server (default $CARLA_HOST:$CARLA_PORT, else localhost:2000)
python sweep.py --out results.csv                    # Problem 1 sweep: camera presets x conditions A/B -> per-frame Ẑ/Z CSV
python sweep.py --configs base,f105 --conds A        # a subset of presets / conditions
python sweep.py --summary results.csv                # summarize ratios by distance bin from a CSV; no CARLA or GPU needed
python tests/test_aw_convert.py                      # HiP-AD <-> Autoware frame conversion tests (also runs under pytest)
python ros/hipad_node.py --ros-args -p use_sim_time:=true -p calib_source:=tf   # ROS 2 node (needs rclpy)
```

The venv uses HiP-AD's official versions: torch 1.13.0+cu117 to match nvcc 11.7, OpenMMLab's prebuilt mmcv-full 1.7.1 wheel, and flash-attn 2.7.0.post2 built from source. HiP-AD's `attention.py` imports `flash_attn` unconditionally. The prebuilt `deformable_aggregation_ext` only loads under torch 1.13, so don't upgrade torch.

### Image (`docker/Dockerfile`)

```bash
docker compose build sv       # = docker build -t sv-hipad-aw:humble -f docker/Dockerfile docker/  (flash-attn build alone takes ~30 min)
```
- Base image: `ghcr.io/autowarefoundation/autoware:universe-devel-cuda-*` (Humble, Universe prebuilt in `/opt/autoware`). HiP-AD lives in the py3.10 venv, so it can import `rclpy` directly. CUDA 11.7 is installed alongside the base image's CUDA 12 and is used only to compile extensions.
- mmdet3d 1.0.0rc6 on py3.10 needs workarounds, all already in the Dockerfile: `--no-build-isolation --no-deps`, numba 0.56.4, and the `mmcv_maximum_version` bump to 1.7.1.
- The CARLA sensor kit (`autoware_carla_interface/config/sensor_mapping.yaml`) uses the same 6-camera rig as Bench2Drive. The HiP-AD ROS node should mirror the inputs and outputs of `autoware_tensorrt_vad` (`/sensing/camera/CAM_*/image_raw`, `camera_info` → `/perception/object_recognition/objects`).
- rviz: `run_autoware.sh` passes `rviz_config:=/tmp/hipad_autoware.rviz`, generated at launch by `scripts/make_rviz.py` from the installed `autoware.rviz`. The `RecognitionResultOnImage` panel shows `/hipad/debug/image` (front cam + HiP-AD boxes/vector map/plan, published only when subscribed). An added "HiP-AD" display group shows `/hipad/debug/map` and `/hipad/debug/plan`. Override with `RVIZ_CONFIG=`.
- Run Autoware + HiP-AD: `bash scripts/run_autoware.sh [Town01] [tf|b2d_default]` inside `sv` (stop: `scripts/stop_autoware.sh`; NPCs: `python scripts/spawn_npcs.py`). Maps come from `~/autoware_data/maps/<Town>` (mounted at `/root/autoware_data`). The image has no Autoware perception artifacts, so by default it runs with `perception:=false` and HiP-AD publishes to `/perception/object_recognition/objects`. GUI (CARLA window and rviz2) goes to host X `:1`; run `xhost +local:root` after each login.
- HiP-AD lite presets (`hipad_runner.LITE_PRESETS`, no retraining; `LITE=` for the run script): S1 = threaded JPEG + GPU preprocessing (same output, ~2x), S2 = S1 + motion head dropped (same det accuracy). S3/S4 truncate the decoder and halve recall, so don't use them. Benchmark: `scripts/bench_lite.py`.
- Drive mode: `DRIVE=true bash scripts/run_autoware.sh` makes HiP-AD's planning head (`plan_speed_5hz`/`plan_spat_2m`) drive the ego through the B2D agent's PID → `/control/command/actuation_cmd` (Autoware planning/control off). Route, `target_point` and `command` come from the CARLA map in B2D leaderboard format (`ros/carla_drive.py`). The ego is `vehicle.mercedes.coupe_2020` (not in the interface's NPC model list). The interface Traffic Manager spawns 30 NPC vehicles and `scripts/spawn_walkers.py` adds 60 pedestrians. On a collision, being stuck or leaving the lane, the node respawns the ego at a free spawn point, resets route/PID/temporal state, and re-initializes localization via `/api/localization/initialize`.
  - Timing: the B2D agent infers and controls every 0.05 s (sim). In drive mode, `SIM_WALL_DT=0.2` (the interface's `max_real_delta_seconds`) runs the sim at about 1/4 real time, so HiP-AD handles every 10 Hz camera set (`dt_sim=0.10s` in the node log). In real time it fell to about 2 Hz, and detection, turning and recovery all lagged. Image subscriptions use depth 1, otherwise stale frames queue up.
  - Steering: the interface low-pass filters `steer_cmd` (tau 0.2 s) and scales it by `steering_curve(|vel.x|)`, where `vel.x` is the world-x component, not speed. With the PID's I-term this gave wide-then-overshooting turns. Drive mode runs a patched copy (`scripts/patch_carla_interface.py` → `/tmp/aw_overlay` on `PYTHONPATH`, `AW_STEER_TAU=0 AW_STEER_RAW=1`); `STEER_PATCH=false` disables it.
  - `carla_drive.SafetyLayer` (`SAFETY=false` to drive with the pure model) sits on top of the HiP-AD plan + PID:
    - lane keeping: pure pursuit on the route lane centre, blended by cross-track error and plan/route angle;
    - curve speed limit, a_lat 2.5;
    - AEB on HiP-AD boxes inside the route corridor;
    - red-light stop: HiP-AD `traffic_light` boxes projected to the front cam, colour from HSV.
  - Scenarios: `scripts/scenarios.py` runs in drive mode (`SCENARIOS=false` to disable; pick types with `SCENARIO_TYPES=`). It places parked / construction / ped_dart / moto_cross / bike_slow ahead on the ego lane, triggers them, and clears them after the ego passes. Walkers (`spawn_walkers.py`) are driven by `WalkerControl` along sidewalks with occasional crossings. AI walker controllers stood still here.
  - Speed comes from SafetyLayer, not the model: `CRUISE_KMH=60`, `MAX_KMH=120`, reduced for curves, lead objects, red lights, nudging and VRU/cone zones. Known limit: HiP-AD detects cones only at about 5–10 m, so at ≥50 km/h a construction zone can still be hit.
  - Weather defaults to `WEATHER=ClearNoon`, applied after the interface's `load_world`. Town01's default weather is rain.
  - Diagnostics: `scripts/lane_monitor.py --sec N` (lateral offset, collisions). CARLA runs `-RenderOffScreen` by default; set `CARLA_WINDOW` for a window.
  - Don't `destroy()` actors/sensors from side scripts in sync mode. A spawn+destroy test killed the CARLA server (2026-11-19).
- In CARLA sync mode a fresh client sees no actors until `world.wait_for_tick()`. Also, `Actor.is_alive` returned False for live actors here, so don't rely on it.
- **carla_sensor_kit TF mirrors the side cameras.** `sensor_kit_calibration.yaml` is written in CARLA coordinates (y = right). The interface spawns the CARLA sensors correctly, but the ROS TF reads the same numbers as right-handed, so FRONT/BACK_LEFT/RIGHT come out swapped left↔right in TF. `hipad_node.py` takes `tf_mirror_y:=true` (the run script's default), which reflects base_link→camera_link. With it, condition-B calib matches the B2D default to about 1e-4. See `aw_convert.mirror_link_pose` and its test.
- The 6 CARLA cameras fire on different sim ticks, so one set spans up to 0.1 s. `sync_slop` must be at least 0.1; at 0.05 no image set ever matches.
- DDS: CycloneDDS (`docker/cyclonedds.xml`), because Fast DDS stalled on the six 1600×900 reliable image streams. It needs host `net.core.rmem_max=2147483647` (plus ipfrag settings, see the xml header) or it won't start.
- Network: the campus captive portal hijacks plain HTTP, so apt needs HTTPS mirrors (ROS: `https://repo.ros2.org/ubuntu/main`).

## Architecture

- `calib.py`: pure numpy. It turns CARLA camera mount parameters (`x, y, z, pitch, yaw, fov`) into the per-camera `lidar2cam`, `cam2img`, and `lidar2img` 4x4 matrices that HiP-AD expects. `DEFAULT_CAMS` mirrors the Bench2Drive agent's sensor layout (1600x900; the back camera has a 110° FOV). `carla_to_lidar` converts CARLA world points into the B2D lidar frame, for comparing ground truth with detections.
- `hipad_runner.py`: `HipadRunner.infer(imgs_bgr, calib, step, ...)` rebuilds the B2D agent's `run_step` input dict and returns boxes (in the lidar frame) with scores above a threshold, plus their labels and class names.
- `sweep.py`: the Problem 1 experiment. `PRESETS` apply a focal scale, height offset, or pitch offset to all 6 cameras. Each condition (A = default calib, B = recomputed calib) gets its own `HipadRunner`, so their temporal state stays separate. Between presets, `step` jumps by `SEQ_GAP` (10 s), which is past the instance bank's `max_time_interval` (2 s), so temporal memory doesn't carry over. Depth is longitudinal distance from the front camera (ego x − cam x), not range from the lidar.
- `aw_convert.py`: ROS-free conversions between HiP-AD's lidar frame and Autoware's `base_link`/`map`. `base_link` is the rear axle; B2D ego is the vehicle center, which is `base_link` + wheelbase/2 in x. HiP-AD boxes are `[x, y, z, l, w, h, heading_lidar, vx, vy]`: the converter stores `[w, l, h, -heading-π/2]`, but `Bench2DriveDataset.remap_box` (default True) remaps to `[l, w, h, heading]` for training, and CARLA measurement confirms the model outputs that. So heading in `base_link` is `yaw - π/2`. `calib_from_tf` builds the condition-B calibration from TF and `camera_info`.
- `ros/hipad_node.py`: a thin rclpy wrapper. It takes 6 synced images, `camera_info`, odometry and TF, and publishes `PredictedObjects` in `map` (same format as VAD, with no predicted paths) and `DetectedObjects` in `base_link`. `calib_source:=tf` gives condition B; `b2d_default` gives condition A. Output defaults to `~/output/objects`; remap it to `/perception/object_recognition/objects` to replace VAD.
- `smoke_test.py`: spawns the ego vehicle, the 6 cameras, and a target car 20 m ahead in synchronous mode at 20 Hz, then prints detections next to the GT range.

## Coordinate-frame gotchas (read before touching calib)

- The CARLA vehicle frame is **left-handed** (y right; yaw + = turn right). The B2D ego frame is right-handed (y left). Converting between them only flips the sign of y, and therefore the sign of yaw. `DEFAULT_CAMS` / `cams` dicts use **CARLA** conventions.
- The lidar frame is defined by `LIDAR2EGO` (x right, y forward, origin at ego (−0.39, 0, 1.84)). The camera frame is x right, y down, z along the optical axis.
- Model outputs and `target_point` are in the **lidar** frame, so straight ahead 20 m is `(0, 20)`, not `(20, 0)`.

## Runner details that must match the B2D agent

- Images go through a JPEG round-trip at quality 20 (`jpeg_quality`), matching the training distribution. Set it to `0`/`None` to disable.
- The camera order is fixed by `calib.CAMERA`; image and matrix stacks follow it.
- `command` takes the raw Bench2Drive value (1–6, 4 = LANEFOLLOW) and is converted to 0-based internally.
- The model is temporal: `timestamp = step / frame_rate`, so pass increasing `step` values across consecutive frames.
- `__init__` temporarily `chdir`s into `HIPAD_ROOT` because the config's `plugin_dir` is relative. The inference pipeline drops the image-loading transforms because images are passed in memory.
