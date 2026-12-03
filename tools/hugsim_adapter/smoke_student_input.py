# 수정(2026-12-03): HUGSIM 어댑터 입력 경로 검증(새 파일) — nuScenes val 장면 첫 표본을 HUGSIM obs/info 형식으로 바꿔
# hugsim_client.Student 에 넣고, 배포 평가 결과(results.pkl plan_temp_2hz, 같은 체크포인트·같은 선택)와 비교한다.
# 장면 첫 표본이라 시간 메모리가 비어 있어 순차 평가와 같은 조건이다. 차이는 영상 800x450 왕복(축소→확대)과 K 표현뿐이어야 한다.
# 교사 입력 = 같은 표본의 laq_cache(학생 학습·평가와 같은 캐시). --native 1 이면 축소 없이 1600x900 원본(경로 자체 검증).
import argparse
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hugsim_client as HC  # noqa: E402  (import 시 cwd → REPO)
import torch  # noqa: E402

FOLDERS = ("context", "detection", "tracking", "motion", "map", "plan", "action")


def compose(R, t):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t
    return M


def load_q(tok):
    H, M, T = [], [], []
    for i, f in enumerate(FOLDERS):
        d = torch.load(f"data/nuscenes/laq_cache/{f}/{tok}.pt", map_location="cpu")
        H.append(d["hidden"]); M.append(d["attn_mask"]); T.append(torch.full((d["hidden"].shape[0],), i, dtype=torch.long))
    return torch.cat(H)[None], torch.cat(M)[None], torch.cat(T)[None]


def to_obs(info, native):
    import cv2
    obs, cp = {"rgb": {}}, {}
    for cam, c in info["cams"].items():
        p = c["data_path"]
        p = "data/nuscenes/samples/" + p.split("samples/", 1)[1]
        im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        K = np.asarray(c["cam_intrinsic"])
        s = 1.0 if native else 0.5
        if not native:
            im = cv2.resize(im, (800, 450), interpolation=cv2.INTER_AREA)
        W, H = im.shape[1], im.shape[0]
        fx, fy = K[0, 0] * s, K[1, 1] * s
        intr = dict(H=H, W=W, cx=K[0, 2] * s, cy=K[1, 2] * s, fovx=2 * math.atan(W / (2 * fx)), fovy=2 * math.atan(H / (2 * fy)))
        cam2lidar = compose(np.asarray(c["sensor2lidar_rotation"]), np.asarray(c["sensor2lidar_translation"]))
        obs["rgb"][cam] = im
        cp[cam] = dict(intrinsic=intr, l2c=np.linalg.inv(cam2lidar))
    return obs, cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_scenes", type=int, default=3)
    ap.add_argument("--native", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    # pickle: 저장소 자체 산출물(nuScenes infos·평가 결과)
    infos = pickle.load(open("data/infos/nuscenes_infos_val.pkl", "rb"))
    infos = infos["infos"] if isinstance(infos, dict) else infos
    res = pickle.load(open("results/eval_prevfinal_m0_ema_det_sel/results.pkl", "rb"))
    assert len(res) == len(infos), (len(res), len(infos))
    st = HC.Student(HC.DEF_CFG, HC.DEF_CKPT, HC.DEF_OPTS)
    firsts = [i for i in range(len(infos)) if i == 0 or infos[i]["scene_token"] != infos[i - 1]["scene_token"]]
    for k, i in enumerate(firsts[a.start:a.start + a.n_scenes]):
        inf = infos[i]
        obs, cp = to_obs(inf, a.native)
        scale = 1.0 if a.native else 2.0
        # K_of 는 ×2 고정 — native 검증은 영상·K 를 1600 기준으로 넘기므로 ×2 를 상쇄하려고 반 크기 intr 로 바꾼다
        if a.native:
            for c in cp.values():
                it = c["intrinsic"]
                for key in ("cx", "cy"):
                    it[key] /= 2
                it["W"], it["H"] = it["W"] / 2, it["H"] / 2
        info = dict(cam_params=cp, ego_rot=[0.0, 0.0, 0.0], ego_pos=[0.0, 0.0, 0.0], _cam_rect=np.eye(4),
                    timestamp=inf["timestamp"] / 1e6, command=int(np.argmax(inf["gt_ego_fut_cmd"])))
        # 시간 메모리 초기화: 새 장면이라 scene_token 을 장면마다 다르게(학생 instance bank 는 같은 토큰이면 이어 쓴다)
        data = st.build_input(obs, info, 100000 + k, load_q(inf["token"]))
        data["img_metas"].data[0][0]["scene_token"] = inf["scene_token"]
        traj, b = st.plan(data)
        ref = res[i]["img_bbox"]["plan_temp_2hz"].numpy()
        print(f"scene{k} idx{i} cmd {info['command']} ours end {traj[-1].round(2)} ref end {ref[-1].round(2)} "
              f"maxdiff {np.abs(traj - ref).max():.3f} m  sum {scale}", flush=True)


if __name__ == "__main__":
    main()
