# 신규(2026-12-01): B2D GGS 교사 기하 npz 빌더(docs/ggs_planner_design_20261201.md §3.6 의 B2D 짝). CPU 전용, 기존 소스 무수정.
"""B2D 교사 캐시 색인의 생성 답(gen_text)을 B2D 엄격 파서(tools/vla_teacher/common_b2d.parse_answer)로 풀어
GGS 로더 형식(tools/navsim/epdms92_lang/teacher_answers.encode 와 같은 행 규약) npz 로 쓴다.

[좌표]
  B2D 교사 답 = B2D 라이다 프레임(+x 오른쪽, +y 전방, m, 원점 = 라이다 원점; common_b2d '표본 묶음 규약'·instruction 문장).
  B2D 학생 계획·GT 상자·projection_mat 도 같은 라이다 프레임(configs/b2d/v2_teacher/stage2/train.py plan_diffusion 주석,
  dataset.get_ego_temporal_trajs = world2lidar). 이 파일이 --align 으로 수치 입증한다(축 변환 후보 6 개 비교).
  npz 는 ggs_teacher.teacher_gaussians 가 가정하는 encode 규약 "ego_flu"(x 전방, y 왼쪽)로 저장: x_e = y_t, y_e = −x_t
  (NAVSIM teacher_answers.t2e 와 같은 식). 원점은 라이다 원점 그대로(자차 상자 중심은 전방 +0.39 m — b2d_conventions_train.json).
  학생(라이다 프레임)과 맞추려면 ego_flu → lidar: x_l = −y_e, y_l = x_e (meta 에 기록; 결선은 B2D 디코더 사본이 함 — 보고서 참조).
[클래스] B2D 9 → GGS 7 칸(ggs_teacher.N_CLS = 7 고정, 칸 번호는 학습 임베딩·클래스별 보정의 색인일 뿐):
  car·van·truck → 0 car, pedestrian → 1, bicycle → 2, traffic_cone → 3, traffic_light → 4 (NAVSIM 'barrier' 칸 재사용 — B2D 에는
  barrier 클래스가 없어 비어 있는 칸; 신호등은 높이·z 가 달라 따로 보정되도록), traffic_sign → 5 (czone_sign 칸), others → 6 generic_object.
  원래 B2D 클래스는 cls_b2d (n,8)(−1 = 빈 칸)로 따로 저장한다.
[키프레임] 교사 답은 2 Hz 키프레임 token "<clip>/<kf:05d>" 에만 있다. 10 Hz 학습 프레임은 LoadTeacherCacheB2D 와 같은 규칙(kf ≤ f, 나이 ≤ 0.4 s)으로
  키프레임 답을 재사용하므로, 키프레임 라이다 → 세계 변환 kf_lidar2world (n,4,4)를 함께 저장해 로더가 compensate_geom 으로 현재 프레임에 옮기게 한다.
파싱 실패·info 에 없는 token 은 건너뛰지 않고 예외.
사용(cwd = 저장소 루트):
  CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tools/b2d/ggs/build_teacher_geom_b2d.py --out results/ggs_b2d_20261201/teacher_geom_b2d.npz --align
"""
import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools", "vla_teacher"))
import common_b2d as B  # noqa: E402  (B2D 엄격 파서; common_v2 는 nuScenes 판 그대로 — shim 쓰지 않음)

INDEX = os.path.join(ROOT, "data/bench2drive/laq_cache/_index")
CODEBOOK = "/home1/irteam/data-vol1/dl/b2d_v2/teacher/gt_v2_sensor_b2d/b2d_action_codebook.npz"
INFOS = {"train": os.path.join(ROOT, "data/infos/b2d_infos_train.pkl"), "val": os.path.join(ROOT, "data/infos/b2d_infos_val.pkl")}
SECTORS = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]   # 시계방향 45°
CLS7 = ["car", "pedestrian", "bicycle", "traffic_cone", "barrier", "czone_sign", "generic_object"]    # ggs_teacher N_CLS 칸 이름(NAVSIM)
B2D_TO_7 = {"car": 0, "van": 0, "truck": 0, "pedestrian": 1, "bicycle": 2, "traffic_cone": 3,
            "traffic_light": 4, "traffic_sign": 5, "others": 6}
CLS7_B2D_NAME = ["car(car+van+truck)", "pedestrian", "bicycle", "traffic_cone", "traffic_light(barrier 칸)",
                 "traffic_sign(czone_sign 칸)", "others(generic_object)"]
TTC = ["lt2", "2_4", "4_6", "safe"]
F_OBJ, F_MAP = 16, 17
LANE_Y = (0.0, 10.0, 20.0)
# ego_flu → 라이다: x_l = −y_e, y_l = x_e  (R_L_E @ [x_e, y_e])
R_L_E = np.array([[0.0, -1.0], [1.0, 0.0]])


def t2e(xt, yt):
    """B2D 교사/라이다 (x 오른쪽, y 전방) → ego_flu (x 전방, y 왼쪽)."""
    return yt, -xt


def configure():
    k = int(np.load(CODEBOOK)["codebook"].shape[0])
    B.set_action_k(k)
    return k


def encode_b2d(parsed):
    """common_b2d.parse_answer 결과 → obj (8,16), mp (17,), cls_b2d (8,) — teacher_answers.encode 와 같은 행 규약(ego_flu).
    obj: valid, cls7, x, y, length, width, heading_e(rad, nan=na), motion(0 정지·1 이동·2 미상), speed(nan=미상),
         fut1x, fut1y, fut2x, fut2y, fut3x, fut3y(누적 변위 ego_flu, nan=na), ttc(0 lt2·1 2_4·2 4_6·3 safe·4 na)
    mp : valid, pc_dist(B2D = 신호·정지 구역; 없음 30, 안 0), n_div, n_bnd, 단면 0/10/20 × (div_l, div_r, bnd_l, bnd_r)(nan=없음), free"""
    obj = np.zeros((8, F_OBJ)); obj[:, 6] = np.nan; obj[:, 9:15] = np.nan; obj[:, 15] = 4
    cls9 = np.full(8, -1, np.int8)
    for k, o in enumerate(parsed["objects"]):
        x, y = t2e(o["lat"], o["lon"])
        hd = np.nan if o["heading"] is None else -np.deg2rad(45.0 * SECTORS.index(o["heading"]))
        mot = {"static": 0, "moving": 1, "na": 2}[o["motion"]]
        row = [1, B2D_TO_7[o["name"]], x, y, o["length"], o["width"], hd, mot, o["speed"] if o["speed"] is not None else np.nan]
        for f in o["fut"]:
            row += [np.nan, np.nan] if f is None else list(t2e(f[0], f[1]))
        row += [4 if o["ttc"] is None else TTC.index(o["ttc"])]
        obj[k] = row
        cls9[k] = B.DET_CLASSES.index(o["name"])
    mp = np.full(F_MAP, np.nan); mp[0] = 0
    m = parsed["map"]
    if m is not None:
        pc = m["ped_crossing"]
        mp[0] = 1
        mp[1] = 30.0 if pc is None else (0.0 if pc["sector"] == "here" else pc["dist"])
        mp[2], mp[3] = m["n_divider"], m["n_boundary"]
        j = 4
        for y in B.LANE_Y:
            for key in ("div_l", "div_r", "bnd_l", "bnd_r"):
                v = m["lanes"][str(y)][key]
                mp[j] = np.nan if v is None else v; j += 1
        mp[16] = m["free_dist"]
    return obj, mp, cls9


def compensate_geom(obj, mp, T_cur_kf):
    """키프레임 ego_flu → 현재 프레임 ego_flu 강체 변환(2D). T_cur_kf (3,3) 또는 (4,4) — ego_flu 동차 변환.
    물체: 위치·방위·미래 변위 벡터 회전(미래 시각은 키프레임 기준 그대로 — 나이 ≤ 0.4 s, 문서화). 지도: 단면 x_s(0/10/20) 의 표시선 점
    (x_s, ±d) 를 옮긴 뒤 그 y 를 부호 규약(왼쪽 +, 오른쪽 −)으로 다시 씀(x_s 공칭값 유지 — 차선은 진행축으로 길어 전방 이동 오차는 map_sig_long 안).
    값이 반대쪽으로 넘어가면 음수가 될 수 있다(teacher_gaussians 는 my = lat·sign 이라 위치는 정확)."""
    T = np.asarray(T_cur_kf, np.float64)
    if T.shape == (4, 4):
        T = np.array([[T[0, 0], T[0, 1], T[0, 3]], [T[1, 0], T[1, 1], T[1, 3]], [0, 0, 1.0]])
    R, t = T[:2, :2], T[:2, 2]
    dyaw = float(np.arctan2(R[1, 0], R[0, 0]))
    o = np.array(obj, np.float64, copy=True); m = np.array(mp, np.float64, copy=True)
    v = o[:, 0] > 0.5
    o[v, 2:4] = o[v, 2:4] @ R.T + t
    hv = v & np.isfinite(o[:, 6])
    o[hv, 6] = (o[hv, 6] + dyaw + np.pi) % (2 * np.pi) - np.pi
    for j in range(3):
        f = o[:, 9 + 2 * j: 11 + 2 * j]
        ok = v & np.isfinite(f).all(1)
        f[ok] = f[ok] @ R.T
        o[:, 9 + 2 * j: 11 + 2 * j] = f
    if m[0] > 0.5:
        for s, xs in enumerate(LANE_Y):
            for q, sg in enumerate((1.0, -1.0, 1.0, -1.0)):
                val = m[4 + 4 * s + q]
                if np.isfinite(val):
                    p = R @ np.array([xs, sg * val]) + t
                    m[4 + 4 * s + q] = sg * p[1]
    return o.astype(np.asarray(obj).dtype), m.astype(np.asarray(mp).dtype)


def lidar_to_flu_T(T_lidar):
    """라이다 프레임 동차 변환(4,4) → ego_flu 동차 변환(3,3). ego_flu = E·lidar, E = R_L_E^T."""
    E = np.eye(3); E[:2, :2] = R_L_E.T
    T2 = np.array([[T_lidar[0, 0], T_lidar[0, 1], T_lidar[0, 3]], [T_lidar[1, 0], T_lidar[1, 1], T_lidar[1, 3]], [0, 0, 1.0]])
    return E @ T2 @ np.linalg.inv(E)


def read_index(index_dir, want=None):
    recs = {}
    for f in sorted(glob.glob(os.path.join(index_dir, "teacher_*.jsonl"))):
        for line in open(f):
            d = json.loads(line)
            tok = d["token"]
            if want is not None and tok not in want:
                continue
            if tok in recs:
                raise RuntimeError(f"token {tok} 이 색인에 두 번")
            recs[tok] = (d["teacher"], d["part"], d["gen_text"], bool(d["grammar_ok"]), bool(d["parse_ok"]))
    return recs


def load_infos(splits=("train", "val")):
    """info pkl(프로젝트 자체 자료) → (리스트, {(clip, frame): (split, idx)}). NameMapping 적용(데이터셋 load_annotations 와 같음)."""
    sys.path.insert(0, ROOT)
    from projects.mmdet3d_plugin.models.loader.bench2drive.dataset import NameMapping
    out, key = {}, {}
    for sp in splits:
        t0 = time.time()
        infos = pickle.load(open(INFOS[sp], "rb"))
        for i, inf in enumerate(infos):
            inf["gt_names"] = np.array([NameMapping.get(n, n) for n in inf["gt_names"]])
            k = (os.path.basename(inf["folder"].rstrip("/")), int(inf["frame_idx"]))
            if k in key:
                raise RuntimeError(f"info 중복 {k}")
            key[k] = (sp, i)
        out[sp] = infos
        print(f"info {sp} {len(infos)} ({time.time() - t0:.0f}s)", flush=True)
    return out, key


def gt_lidar(inf):
    """학습 GT 와 같은 정의(num_points != 0, B2D 9 클래스)의 상자 중심 (N,2) 라이다 xy, 이름, 원 상자."""
    gb = np.asarray(inf["gt_boxes"], np.float64).reshape(-1, 9)
    gn = np.asarray(inf["gt_names"]).astype(str).reshape(-1)
    keep = (np.asarray(inf["num_points"]).reshape(-1) != 0) & np.isin(gn, B.DET_CLASSES)
    return gb[keep], gn[keep]


CANDS = {  # 교사 (x_t, y_t) → 라이다 후보
    "identity(x,y)": lambda x, y: (x, y),
    "flip_x(-x,y)": lambda x, y: (-x, y),
    "flip_y(x,-y)": lambda x, y: (x, -y),
    "rot180(-x,-y)": lambda x, y: (-x, -y),
    "swap(y,x)": lambda x, y: (y, x),
    "navsim_t2e(y,-x)": lambda x, y: (y, -x),
}


def align_check(toks, parsed_objs, infos, key, stride=1):
    """같은 프레임 GT 상자(info pkl)와 교사 물체 위치 정렬 — 축 변환 후보별 최근접 GT 중심 거리(전체·같은 클래스)."""
    res = {c: dict(any=[], same=[]) for c in CANDS}
    hd_err, n_tok = [], 0
    for i in range(0, len(toks), stride):
        clip, kf = toks[i].rsplit("/", 1)
        sp, j = key[(clip, int(kf))]
        gb, gn = gt_lidar(infos[sp][j])
        if len(gb) == 0:
            continue
        n_tok += 1
        for o in parsed_objs[i]:
            for c, fn in CANDS.items():
                x, y = fn(o["lat"], o["lon"])
                d = np.hypot(gb[:, 0] - x, gb[:, 1] - y)
                res[c]["any"].append(float(d.min()))
                m = gn == o["name"]
                res[c]["same"].append(float(d[m].min()) if m.any() else np.inf)
            # 방위 검사(identity 후보, 같은 클래스 2 m 짝, 방향 있는 클래스): 교사 ego_flu 방위 vs GT 라이다 yaw(remap) → ego_flu
            if o["heading"] is not None and o["name"] in ("car", "van", "truck"):
                m = np.where(gn == o["name"])[0]
                if len(m):
                    d = np.hypot(gb[m, 0] - o["lat"], gb[m, 1] - o["lon"])
                    if d.min() < 2.0:
                        g = gb[m[int(d.argmin())]]
                        yaw_l = -(g[6] + np.pi / 2)                       # dataset.get_ann_info remap_box
                        yaw_e = yaw_l - np.pi / 2                           # 라이다 → ego_flu
                        te = -np.deg2rad(45.0 * SECTORS.index(o["heading"]))
                        hd_err.append(abs((te - yaw_e + np.pi) % (2 * np.pi) - np.pi))
    out = {}
    for c, r in res.items():
        a, s = np.array(r["any"]), np.array(r["same"])
        out[c] = dict(n=len(a), med_any=float(np.median(a)), frac2_any=float((a < 2).mean()),
                      med_same=float(np.median(s)), frac2_same=float((s < 2).mean()), frac05_same=float((s < 0.5).mean()))
    he = np.degrees(np.array(hd_err))
    out["_heading_identity_vehicle"] = dict(n=len(he), med_abs_deg=float(np.median(he)) if len(he) else None,
                                            frac_le_22_5=float((he <= 22.5 + 1e-6).mean()) if len(he) else None)
    out["_n_frames"] = n_tok
    return out


def ego_future_direction(infos, stride=20):
    """GT 자차 미래(3 s = 30 프레임 뒤) 위치를 현재 라이다 프레임에서(dataset.get_ego_temporal_trajs 와 같은 식) — 평균 방향."""
    out = {}
    for sp, inf in infos.items():
        xy = []
        for i in range(0, len(inf) - 30, stride):
            a, b = inf[i], inf[i + 30]
            if a["folder"] != b["folder"] or b["frame_idx"] != a["frame_idx"] + 30:
                continue
            T = a["sensors"]["LIDAR_TOP"]["world2lidar"] @ np.linalg.inv(b["sensors"]["LIDAR_TOP"]["world2lidar"])
            xy.append(T[:2, 3])
        xy = np.array(xy)
        mv = np.linalg.norm(xy, axis=1) > 1.0
        out[sp] = dict(n=len(xy), n_moving=int(mv.sum()), mean_x=float(xy[mv, 0].mean()), mean_y=float(xy[mv, 1].mean()),
                       frac_y_gt_abs_x=float((xy[mv, 1] > np.abs(xy[mv, 0])).mean()), median_y=float(np.median(xy[mv, 1])),
                       stride=stride)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=INDEX)
    ap.add_argument("--out", required=True)
    ap.add_argument("--align", action="store_true", help="GT 정렬 검사·자차 미래 방향 검사(json)")
    ap.add_argument("--align-stride", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    K = configure()
    recs = read_index(a.index)
    print(f"색인 {len(recs)} token ({time.time() - t0:.0f}s)", flush=True)
    toks = np.array(sorted(recs))
    n = len(toks)
    OBJ = np.zeros((n, 8, F_OBJ), np.float32); MP = np.zeros((n, F_MAP), np.float32)
    C9 = np.full((n, 8), -1, np.int8)
    TE = np.empty(n, "<U1"); PA = np.empty(n, "<U8")
    parsed_objs = []
    nflag = 0
    for i, t in enumerate(toks):
        te, pa, txt, gok, pok = recs[t]
        nflag += int(not (gok and pok))
        try:
            parsed = B.parse_answer(txt)
        except Exception as e:
            raise RuntimeError(f"파싱 실패 token {t}: {e}\n{txt[:300]}")
        OBJ[i], MP[i], C9[i] = encode_b2d(parsed)
        TE[i], PA[i] = te, pa
        parsed_objs.append(parsed["objects"])
    # 교차 적합: train.A/val.A ← 교사 B, train.B/val.B ← 교사 A
    bad = [t for t, te, pa in zip(toks, TE, PA) if (te == "A") != pa.endswith(".B")]
    if bad:
        raise RuntimeError(f"교차 적합 규칙 위반 {len(bad)}: {bad[:5]}")
    print(f"파싱·부호화 {n} ({time.time() - t0:.0f}s)", flush=True)
    infos, key = load_infos()
    L2W = np.zeros((n, 4, 4), np.float64)
    for i, t in enumerate(toks):
        clip, kf = t.rsplit("/", 1)
        if (clip, int(kf)) not in key:
            raise RuntimeError(f"info pkl 에 없는 교사 token {t}")
        sp, j = key[(clip, int(kf))]
        L2W[i] = np.linalg.inv(infos[sp][j]["sensors"]["LIDAR_TOP"]["world2lidar"])
    meta = dict(index=a.index, n=n, F_OBJ=F_OBJ, F_MAP=F_MAP, action_k=K, frame="ego_flu (x 전방, y 왼쪽), 원점 = B2D 라이다 원점",
                teacher_frame="B2D 라이다 (x 오른쪽, y 전방)", flu_from_teacher="x_e = y_t, y_e = -x_t",
                lidar_from_flu="x_l = -y_e, y_l = x_e", ego_box_center_in_flu=[0.39, 0.0],
                cls7=CLS7, cls7_b2d=CLS7_B2D_NAME, b2d_to_7=B2D_TO_7, b2d_classes=B.DET_CLASSES, index_flag_bad=nflag,
                kf_lidar2world="키프레임 라이다→세계(4,4); 10 Hz 프레임 f 로 옮길 때 T_lidar = world2lidar_f @ kf_lidar2world → lidar_to_flu_T → compensate_geom")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, tokens=toks, teacher=TE, part=PA, obj=OBJ, mp=MP, cls_b2d=C9, kf_lidar2world=L2W,
                        meta=json.dumps(meta, ensure_ascii=False))
    v = OBJ[..., 0] > 0.5
    st = dict(n=n, parts={p: int((PA == p).sum()) for p in sorted(set(PA))}, n_obj_mean=float(v.sum(1).mean()),
              map_valid=float(MP[:, 0].mean()), cls7_count={CLS7_B2D_NAME[c]: int(((OBJ[..., 1] == c) & v).sum()) for c in range(7)},
              heading_nan_frac=float(np.isnan(OBJ[..., 6][v]).mean()), fut_nan_frac=float(np.isnan(OBJ[..., 9][v]).mean()),
              motion_na_frac=float((OBJ[..., 7][v] == 2).mean()), index_flag_bad=nflag, file_bytes=os.path.getsize(a.out))
    if a.align:
        st["align"] = align_check(toks, parsed_objs, infos, key, a.align_stride)
        st["ego_future_dir_lidar"] = ego_future_direction(infos)
    st["seconds"] = time.time() - t0
    json.dump(st, open(a.out.replace(".npz", "_stats.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(st, ensure_ascii=False, indent=1), "\nGEOM_B2D_DONE", flush=True)


if __name__ == "__main__":
    main()
