---
license: cc-by-4.0
tags: [autonomous-driving, hd-map, lanelet2, carla, opendrive, autoware]
---
# Kookmin University campus HD map & CARLA digital twin

| path | content |
|---|---|
| `maps/Kookmin_carla_3d/` | CARLA 0.9.15 world: `carla_map.xodr`, `carla_props.json`, Lanelet2 (`lanelet2_map.osm`, garage floors `layers/B1–B3`) |
| `maps/Kookmin/` | Autoware map (Lanelet2 + OpenDRIVE; `pointcloud_map.pcd` only if exported with `--with-pcd`), EPSG:5186 |
| `hdmap/` | vector HD map (`.gpkg`), refined Lanelet2 v2026-11-20, HiP-AD/Bench2Drive map infos (`.pkl`), Sonata 6-camera calibration |
| `experiments/p1,p2,p4/` | per-frame CSVs of the perception studies (distance bias, unseen objects, labeling policy) |
| `paper/` | stage-by-stage results PDF (S1–S9) and the numbers behind the figures |

Built automatically from one drive of a Sonata DN8 test vehicle (VLP-32C, 6 cameras, RTK-INS) plus public orthophotos.
Raw sensor logs and camera images are not released (privacy). Code: see the GitHub repository.

## License
CC BY 4.0 (see `LICENSE.md`). Map parts digitised with reference to VWorld (공간정보 오픈플랫폼 브이월드) — please keep the attribution.
