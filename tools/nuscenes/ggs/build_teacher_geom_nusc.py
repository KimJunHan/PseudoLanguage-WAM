# 신규(2026-12-01): GGS-N(nuScenes) 교사 기하 npz — 설계 docs/ggs_planner_design_20261201.md §4.2, 준비 문서 docs/ggs_nusc_b2d_prep_20261201.md.
#   NAVSIM 빌더(tools/navsim/ggs/build_teacher_geom.py, 읽기만)와 같은 출력 형식(tokens, obj (n,8,16), mp (n,17), teacher, part)을 만든다.
#   GGS 머리(models/decoder/noise_t/ggs_teacher.py teacher_gaussians)는 'GGS 프레임'(x 전방·y 왼쪽, NAVSIM teacher_answers.encode 규약)을 가정한다.
#   nuScenes 는 교사 프레임 = 라이다 프레임(x 오른쪽·y 전방, 원점 라이다) = 계획 프레임(gt_ego_fut_trajs·plan_diffusion 정규화가 y 전방)이라
#   기하는 라이다 → GGS 프레임 회전 x_g = y_l, y_g = −x_l (NAVSIM 의 t2e 와 같은 식) 하나로 옮기고, 원점은 라이다 그대로 둔다.
#   계획 궤적·투영 행렬 쪽의 같은 회전은 nuScenes 결선(models/decoder/noise_t/ggs_nusc.py)이 맡는다.
#   클래스: nuScenes 10 → GGS 7(NAVSIM 목록 car, pedestrian, bicycle, traffic_cone, barrier, czone_sign, generic_object):
#     car·truck·bus·trailer·construction_vehicle → 0(차량), pedestrian → 1, bicycle·motorcycle → 2, traffic_cone → 3, barrier → 4. (5·6 미사용)
#     원래 nuScenes 클래스 번호는 obj_cls10 (n,8) 로 따로 남긴다(정보 손실 없음).
#   입력 기하 바꿔 끼우기(--geom): 기본은 교사 답(gen_text)을 엄격 파서(tools/vla_teacher/common_v2.parse_answer)로 직접 푼 값.
#     --geom 에 tools/vla_teacher/geom/build_teacher_geom.py 형식 npz(tokens, obj (N,8,13) [x,y,L,W,cos,sin,speed,dx1..dy3] 라이다 프레임,
#     obj_valid, map (N,16), map_valid; 보정판은 같은 키 + 확신도·보정 속도)를 주면 위치·크기·속력·미래 변위·지도 횡거리를 그 npz 값으로 바꾼다
#     (범주형 — 클래스·방위·운동·TTC — 은 교사 답에서). 칸 유효 마스크가 교사 답과 다르면 예외. 보정판의 추가 배열(--conf-key, --vel-key)은
#     obj_conf (n,8), obj_vel (n,8,2)(GGS 프레임으로 회전) 로 그대로 옮긴다(현재 GGS 머리는 읽지 않음 — 쓰려면 별도 사전 등록).
#   교사 답이 없는 token·파싱 실패는 건너뛰지 않고 예외로 멈춘다.
#   사용: PYTHONPATH=. python tools/nuscenes/ggs/build_teacher_geom_nusc.py --out results/ggs_nusc_20261201/teacher_geom_nusc_train.npz \
#           [--pkl data/infos/nuscenes_infos_train.pkl] [--geom data/nuscenes/laq_cache/geom/teacher_geom.npz]
import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "vla_teacher"))
import common_v2 as C  # noqa: E402

SECTORS = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]   # 시계방향 45°(NAVSIM encode 와 같음)
NUSC_CLS = ["car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle", "pedestrian", "traffic_cone"]
TO_GGS = dict(car=0, truck=0, construction_vehicle=0, bus=0, trailer=0, pedestrian=1, bicycle=2, motorcycle=2, traffic_cone=3, barrier=4)
TTC = ["lt2", "2_4", "4_6", "safe"]
F_OBJ, F_MAP = 16, 17
FRAME = "GGS 프레임: 라이다(x 오른쪽, y 전방)를 회전 x_g = y_l, y_g = -x_l (x 전방, y 왼쪽), 원점 = 라이다(LIDAR_TOP)"


def l2g(x, y):
    """라이다(x 오른쪽, y 전방) → GGS(x 전방, y 왼쪽)."""
    return y, -x


def encode(p):
    """common_v2.parse_answer 결과 → (obj (8,16), mp (17,), cls10 (8,)). NAVSIM teacher_answers.encode 와 같은 열 규약."""
    obj = np.zeros((8, F_OBJ)); obj[:, 6] = np.nan; obj[:, 8] = np.nan; obj[:, 9:15] = np.nan; obj[:, 15] = 4
    c10 = np.full(8, -1, np.int64)
    if len(p["objects"]) > 8:
        raise ValueError(f"물체 칸 {len(p['objects'])} > 8")
    for k, o in enumerate(p["objects"]):
        x, y = l2g(o["lat"], o["lon"])
        hd = np.nan if o["heading"] is None else -np.deg2rad(45.0 * SECTORS.index(o["heading"]))
        mot = {"static": 0, "moving": 1, "na": 2}[o["motion"]]
        row = [1, TO_GGS[o["name"]], x, y, o["length"], o["width"], hd, mot, o["speed"] if o["speed"] is not None else np.nan]
        for f in o["fut"]:
            row += [np.nan, np.nan] if f is None else list(l2g(f[0], f[1]))
        row += [4 if o["ttc"] is None else TTC.index(o["ttc"])]
        obj[k] = row
        c10[k] = NUSC_CLS.index(o["name"])
    mp = np.full(F_MAP, np.nan); mp[0] = 0
    m = p["map"]
    if m is not None:
        pc = m["ped_crossing"]
        mp[0] = 1
        mp[1] = 30.0 if pc is None else (0.0 if pc["sector"] == "here" else pc["dist"])
        mp[2], mp[3] = m["n_divider"], m["n_boundary"]
        j = 4
        for yy in C.LANE_Y:
            for key in ("div_l", "div_r", "bnd_l", "bnd_r"):
                v = m["lanes"][str(yy)][key]
                mp[j] = np.nan if v is None else v; j += 1
        mp[16] = m["free_dist"]
    return obj, mp, c10


def apply_geom(obj, mp, g_obj, g_ov, g_map, g_mv, tok):
    """바꿔 끼울 기하(라이다 프레임, tools/vla_teacher/geom/build_teacher_geom.py 규약)로 수치 칸을 덮어쓴다. 범주형은 그대로."""
    v = obj[:, 0] > 0.5
    if not np.array_equal(v, g_ov.astype(bool)):
        raise ValueError(f"{tok}: 기하 npz 칸 유효 {g_ov.astype(int).tolist()} ≠ 교사 답 {v.astype(int).tolist()}")
    out = obj.copy()
    for k in np.where(v)[0]:
        x, y = l2g(g_obj[k, 0], g_obj[k, 1])
        out[k, 2], out[k, 3], out[k, 4], out[k, 5] = x, y, g_obj[k, 2], g_obj[k, 3]
        if np.isfinite(out[k, 8]) or np.isfinite(g_obj[k, 6]):
            out[k, 8] = g_obj[k, 6]
        for j in range(3):
            if np.isfinite(out[k, 9 + 2 * j]):          # 교사 답에서 미상('<na>')인 미래는 미상으로 둔다(구 npz 는 0 으로 채웠다)
                out[k, 9 + 2 * j], out[k, 10 + 2 * j] = l2g(g_obj[k, 7 + 2 * j], g_obj[k, 8 + 2 * j])
    mo = mp.copy()
    if mp[0] > 0.5:
        # 구 npz map 열: [pc, n_div, n_bnd, 단면 0/10/20 × (div_l, div_r, bnd_l, bnd_r), free] — 값 유효 마스크 map_valid
        for j in range(12):
            if np.isfinite(mp[4 + j]) != bool(g_mv[3 + j]):
                raise ValueError(f"{tok}: 지도 칸 {j} 유효가 교사 답과 다르다")
            if g_mv[3 + j]:
                mo[4 + j] = g_map[3 + j]
        if g_mv[15]:
            mo[16] = g_map[15]
    return out, mo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default=os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"))
    ap.add_argument("--index", default=os.path.join(ROOT, "data/nuscenes/laq_cache/_index"))
    ap.add_argument("--geom", default=None, help="바꿔 끼울 기하 npz(라이다 프레임). 없으면 교사 답 값")
    ap.add_argument("--conf-key", default=None, help="--geom npz 의 물체 확신도 배열 키 (N,8)")
    ap.add_argument("--vel-key", default=None, help="--geom npz 의 보정 속도 배열 키 (N,8,2) 라이다 프레임")
    ap.add_argument("--speed-key", default=None, help="--geom npz 의 보정 속력 배열 키 (N,8) — 주면 obj 열 8(속력)을 이것으로")
    ap.add_argument("--max", type=int, default=0, help="시험용: 앞 N 개 token 만")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    infos = pickle.load(open(a.pkl, "rb"))["infos"]
    want = [i["token"] for i in infos]
    scene = {i["token"]: i["scene_token"] for i in infos}
    if a.max:
        want = want[:a.max]
    ws = set(want)
    recs = {}
    for fn in ("teacher_A.jsonl", "teacher_B.jsonl"):
        for line in open(os.path.join(a.index, fn)):
            i = line.find('"token": "')
            tok = line[i + 10:i + 42]
            if tok not in ws:
                continue
            d = json.loads(line)
            assert d["token"] == tok
            if tok in recs:
                raise RuntimeError(f"token {tok} 이 색인에 두 번")
            if d.get("scene_token") not in (None, scene[tok]):
                raise RuntimeError(f"token {tok} 장면 불일치")
            recs[tok] = (d["teacher"], d["part"], d["gen_text"])
        print(f"{fn} 누적 {len(recs)} ({time.time() - t0:.0f}s)", flush=True)
    miss = ws - set(recs)
    if miss:
        raise RuntimeError(f"교사 답 없는 token {len(miss)} 개, 예 {sorted(miss)[:5]}")
    G = None
    if a.geom:
        z = np.load(a.geom)
        gt_ = z["tokens"].astype(str)
        gi = {t: k for k, t in enumerate(gt_)}
        G = dict(obj=z["obj"], ov=z["obj_valid"], map=z["map"], mv=z["map_valid"], idx=gi,
                 conf=z[a.conf_key] if a.conf_key else None, vel=z[a.vel_key] if a.vel_key else None,
                 speed=z[a.speed_key] if a.speed_key else None)
        if G["obj"].shape[1:] != (8, 13) or G["map"].shape[1:] != (16,):
            raise ValueError(f"--geom 모양 obj {G['obj'].shape} map {G['map'].shape} (기대 (N,8,13), (N,16))")
        gm = ws - set(gi)
        if gm:
            raise RuntimeError(f"--geom 에 없는 token {len(gm)} 개")
    toks = np.array(sorted(want))
    n = len(toks)
    OBJ = np.zeros((n, 8, F_OBJ), np.float32); MP = np.zeros((n, F_MAP), np.float32); C10 = np.zeros((n, 8), np.int8)
    TE = np.empty(n, "<U1"); PA = np.empty(n, "<U8"); SC = np.empty(n, "<U32")
    CONF = np.full((n, 8), np.nan, np.float32) if (G and G["conf"] is not None) else None
    VEL = np.full((n, 8, 2), np.nan, np.float32) if (G and G["vel"] is not None) else None
    for i, t in enumerate(toks):
        te, pa, txt = recs[t]
        try:
            parsed = C.parse_answer(txt)
        except Exception as e:
            raise RuntimeError(f"파싱 실패 token {t}: {e}\n{txt[:300]}")
        o, m, c10 = encode(parsed)
        if G is not None:
            k = G["idx"][t]
            o, m = apply_geom(o, m, G["obj"][k], G["ov"][k], G["map"][k], G["mv"][k], t)
            if G["speed"] is not None:
                o[:, 8] = np.where(o[:, 0] > 0.5, G["speed"][k], o[:, 8])
            if CONF is not None:
                CONF[i] = G["conf"][k]
            if VEL is not None:
                vx, vy = l2g(G["vel"][k][:, 0], G["vel"][k][:, 1])
                VEL[i] = np.stack([vx, vy], -1)
        OBJ[i], MP[i], C10[i], TE[i], PA[i], SC[i] = o, m, c10, te, pa, scene[t]
        if i % 5000 == 0:
            print(f"encode {i}/{n} ({time.time() - t0:.0f}s)", flush=True)
    # 교차 적합: 교사 A → train.B, 교사 B → train.A (fold_split.json assignment)
    bad = [t for t, te, pa in zip(toks, TE, PA) if (te == "A") != pa.endswith(".B")]
    if bad:
        raise RuntimeError(f"교차 적합 위반 {len(bad)} 개, 예 {bad[:3]}")
    extra = {}
    if CONF is not None:
        extra["obj_conf"] = CONF
    if VEL is not None:
        extra["obj_vel"] = VEL
    meta = dict(pkl=a.pkl, n=n, F_OBJ=F_OBJ, F_MAP=F_MAP, frame=FRAME, geom=a.geom, conf_key=a.conf_key, vel_key=a.vel_key,
                speed_key=a.speed_key, cls_map="nuScenes10→GGS7 " + json.dumps(TO_GGS), source="teacher_{A,B}.jsonl gen_text(교차 적합)")
    np.savez_compressed(a.out, tokens=toks, teacher=TE, part=PA, scene=SC, obj=OBJ, mp=MP, obj_cls10=C10, meta=json.dumps(meta, ensure_ascii=False),
                        **extra)
    st = dict(n=n, n_obj_mean=float(OBJ[..., 0].sum(1).mean()), map_valid=float(MP[:, 0].mean()),
              cls7_hist=np.bincount(OBJ[..., 1][OBJ[..., 0] > 0.5].astype(int), minlength=7).tolist(),
              fut_na=float(np.isnan(OBJ[..., 9])[OBJ[..., 0] > 0.5].mean()), geom=a.geom, extra=sorted(extra), seconds=time.time() - t0)
    json.dump(st, open(a.out.replace(".npz", "_stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False), "\nGEOM_DONE", flush=True)


if __name__ == "__main__":
    main()
