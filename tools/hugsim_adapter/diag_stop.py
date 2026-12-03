# 수정(2026-12-03): HUGSIM 폐쇄루프 정지 원인 진단(새 파일) — 저장된 렌더 프레임(teacher_frames/<step>/CAM_*.jpg, 1600x900)으로
#   같은 프레임에 (a) 교사 프롬프트 자차 속도만 바꾼 교사 출력, (b) 교사 0 은닉 을 학생에 넣어 계획 끝점과 교사 Intent/Action 줄을 비교.
#   장면 첫 프레임만 쓰므로 시간 메모리는 비어 있다(폐쇄루프 step 0 과 같은 조건).
import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hugsim_client as HC  # noqa: E402
import online_teacher_nusc as OT  # noqa: E402
import torch  # noqa: E402


def cam_params(path):
    import yaml
    from scipy.spatial.transform import Rotation as R
    c = yaml.safe_load(open(path))
    P = lambda r, t: np.block([[R.from_euler("XYZ", r, degrees=True).as_matrix(), np.asarray(t)[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])  # noqa: E731
    cp = {}
    for k, v in c["cams"].items():
        it = dict(v["intrinsics"])
        it["fovx"], it["fovy"] = math.radians(it["fovx"]), math.radians(it["fovy"])
        cp[k] = dict(intrinsic=it, l2c=P(v["extrinsics"]["l2c_rot"], v["extrinsics"]["l2c_trans"]))
    rect = P(c["cam_rect"]["rot"], c["cam_rect"]["trans"])
    return cp, rect


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--speeds", default="1.0,3.0,5.8")
    a = ap.parse_args()
    cp, rect = cam_params("/home1/irteam/data-vol1/src/HUGSIM/configs/sim/nuscenes_camera.yaml")
    d = Path(a.frames) / f"{a.step:05d}"
    paths = [str(d / f"{c}.jpg") for c in OT.QWEN_ORDER]
    obs = {"rgb": {c: cv2.resize(cv2.cvtColor(cv2.imread(str(d / f"{c}.jpg")), cv2.COLOR_BGR2RGB), (800, 450),
                                 interpolation=cv2.INTER_AREA) for c in OT.QWEN_ORDER}}
    st = HC.Student(HC.DEF_CFG, HC.DEF_CKPT, HC.DEF_OPTS)
    t = OT.OnlineTeacherNusc(engine="fast", frame_dir=Path(a.frames).parent / "diag_tmp")
    L = (1832, 168, 40, 240, 68, 13, 8)
    zeros = (torch.zeros(1, sum(L), 1536, dtype=torch.bfloat16), torch.ones(1, sum(L), dtype=torch.uint8),
             torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(L)])[None])
    runs = [("zeros", None)] + [(f"v={v}", float(v)) for v in a.speeds.split(",")]
    for k, (name, v) in enumerate(runs):
        if v is None:
            q, ans = zeros, ""
        else:
            rec = t.make_record(k, paths, None, 2, (v, 0.0, 0.0))
            hs, gen, _ = t(rec)
            q = t.to_student(hs)
            txt = t.decode_text(gen)
            ans = " | ".join(x for x in txt.split("\n") if x.startswith(("Intent", "Action")))
        info = dict(cam_params=cp, ego_rot=[0.0, 0.0, 0.0], ego_pos=[0.0, 0.0, 0.0], _cam_rect=rect,
                    timestamp=1000.0 * (k + 1), command=2)   # 1000 s 간격 = 실행마다 시간 메모리 초기화(max_time_interval 2 s)
        traj, b = st.plan(st.build_input(obs, info, 900000 + k, q))
        top = b["plan_mode_probs"].float().softmax(-1).max().item() if "plan_mode_probs" in b else float("nan")
        print(f"[{name}] plan end ({traj[-1, 0]:.2f}, {traj[-1, 1]:.2f}) 1s {traj[1, 1]:.2f} | {ans[:200]}", flush=True)


if __name__ == "__main__":
    main()
