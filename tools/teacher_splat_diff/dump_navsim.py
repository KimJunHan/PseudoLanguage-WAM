# 신규(2026-12-02): Teacher-Splatted Selective Diffusion L1 NAVSIM train 선별 기록(docs/teacher_splatted_diffusion_20261202.md §4.1, §7).
#   tools/navsim/epdms92/dump_eval_features_map.py(GGS-G1·행동 머리 덤프와 같은 평가 경로: test 파이프라인·배치 1·창 경계 뱅크 초기화·
#   HIPAD_DAF_DETERMINISTIC=1·cudnn_benchmark False·seed 0)의 창 선택·덩어리 ann·명령 묶음 함수를 import 해 쓰고, 추론 루프만 옮겨
#   계획 확산 모듈을 TeacherSplattedPlanDiffusionExt 로 바꾼다(매개변수 그대로). 기존 소스 무수정.
#   창 = navtrain 후보 창(navtest 모양 4 프레임 ∧ navtrain 지표 캐시)을 sha256(navsim_token) 오름차순 놓은 순위 [start, start+count)
#   (기본 35000..36999 — 보류 0..4999·안전 헤드 5000..34999 밖). 창 안 4 프레임 모두 교사 장 적용(교사 기하 npz 는 navtrain 전 프레임 token).
#   군: O(현행) / T(교사) / S(로그 단위 Sattolo — 창 w 의 k 번째 프레임은 공여 창(다른 scene_token)의 k 번째 프레임 교사 장) / Td / Tr.
#   산출 = score_chain_states.py 입력 형식 modes.npz(tokens, modes16, poses16, raw16, resc16, sel …) + 진단, DONE.
#   사용: HIPAD_DAF_DETERMINISTIC=1 CUDA_VISIBLE_DEVICES=3 HEADROOM_ALLOW_GPU=3 python tools/teacher_splat_diff/dump_navsim.py --seed s --arm T --out DIR
import argparse
import json
import os
import os.path as osp
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = osp.abspath(osp.join(osp.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, osp.join(ROOT, "tools/navsim/headroom"))
sys.path.insert(0, osp.join(ROOT, "tools/navsim/epdms92"))
import dump_eval_features_map as DF  # noqa: E402

DM, PN, F = DF.DM, DF.PN, DF.F
from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmdet.apis import set_random_seed  # noqa: E402
from mmdet.datasets import build_dataset  # noqa: E402
from mmdet.datasets import build_dataloader as build_dataloader_origin  # noqa: E402

CFG = "configs/navsim/v2_teacher/stage2/test_e3_nuim_gtfilt_vz0_b32.py"
CKPT = "results/grpo_navsim_safe_20261116/runs/full_s{}/final_ema.pth"
ARMS = {"O": ("off", True, True), "T": ("teacher", True, True), "S": ("teacher", True, True),
        "Td": ("teacher", False, True), "Tr": ("teacher", True, False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--start", type=int, default=35000); ap.add_argument("--count", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--metric-cache", default="/home1/irteam/data-vol1/datasets/navsim/exp/metric_cache_navtrain")
    a = ap.parse_args()
    dev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if dev == "1" or not ((dev == "0" and os.environ.get("HIPAD_ALLOW_GPU0") == "1") or (dev == "3" and os.environ.get("HEADROOM_ALLOW_GPU") == "3")
                          or (dev == "2" and os.environ.get("EPDMS92_ALLOW_GPU2") == "1")):
        raise SystemExit(f"GPU{dev} 불허(GPU1 금지)")
    if os.environ.get("HIPAD_DAF_DETERMINISTIC") != "1":
        raise SystemExit("HIPAD_DAF_DETERMINISTIC=1 필요")
    os.chdir(ROOT)
    torch.set_num_threads(1)   # 교사 장 CPU 연산(teacher_gaussians)이 fork 데이터 워커와 OMP 스레드 풀을 공유해 종료 때 회전 대기(스모크 16:53 확인) → 주 프로세스 CPU 스레드 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE").exists():
        print(f"[완료] {out}"); return
    cfg = Config.fromfile(CFG)
    F.import_plugin(cfg)
    torch.backends.cudnn.benchmark = False
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.pop("samples_per_gpu", None)
    set_random_seed(0, deterministic=False)
    infos, meta, pick, sel_info = DF.select_windows(cfg, a.start, a.count, a.metric_cache, None)
    from tools.teacher_splat_diff import field as FL
    from tools.teacher_splat_diff import field_ggs as FG
    model = F.build_model(cfg, CKPT.format(a.seed))
    PN.check_reset_on_scene(model)
    head = model.head.onedecoder_head
    pdec = head.plan_decoder
    if pdec.rescore_mode != "box" or not pdec.with_rescore or list(pdec.anchor_types) != [("temp", "2hz")]:
        raise RuntimeError("가정 위반(rescore box·temp 2hz)")
    TX = FG.plugin_module("plan_diffusion_teacher_ext")
    mode, refl, dirn = ARMS[a.arm]
    nA = int(head.plan_instance_bank.anchor.shape[0])
    TX.TeacherSplattedPlanDiffusionExt.convert(head.plan_diffusion, mode, tau_groups=[("temp", "2hz", nA)],
                                               ego_lw=(float(pdec.ego_size[0]), float(pdec.ego_size[1])), teacher_reflect=refl, teacher_direction=dirn)
    diff = head.plan_diffusion
    gt = FG.GeomTable("navsim")
    # 공여(S): 창 단위 Sattolo(원 scene_token 이 다른 창), 창 안 같은 위치 프레임
    wscene = [infos[w[-1]]["scene_token"] for w in pick]
    donor_w = FL.scene_shuffle_rows(wscene, seed=0) if a.arm == "S" else np.arange(len(pick))
    if a.arm == "S" and any(wscene[i] == wscene[donor_w[i]] for i in range(len(pick))):
        raise RuntimeError("공여 창이 같은 scene")
    cap = {}
    orig = pdec.rescore

    def wrapped(plan_cls, *args, **kw):
        cap["raw"] = plan_cls.detach().float().cpu().numpy().copy()
        r = orig(plan_cls, *args, **kw)
        cap["resc"] = r[0].detach().float().cpu().numpy().copy()
        return r
    pdec.rescore = wrapped
    dp = MMDataParallel(model.cuda(), device_ids=[0])
    from projects.mmdet3d_plugin.models.loader.navsim.dataset import plan_lidar_to_ego_poses  # noqa: E402
    ann = out / "ann.pkl"
    DF.write_chunk_ann(infos, meta, pick, a.start, ann)
    ds = build_dataset(PN.navtrain_dataset_cfg(cfg, str(ann)))
    # 데이터셋 프레임 순서 = pick 창 순서 × 창 안 프레임 순서(write_chunk_ann) — 공여 프레임 token 표
    flat_src = [infos[i]["token"] for w in pick for i in w]
    if [x["token"] for x in ds.data_infos] != flat_src:
        raise RuntimeError("데이터셋 프레임 순서가 창 순서와 다름")
    wlen = [len(w) for w in pick]; woff = np.cumsum([0] + wlen)
    donor_tok = []
    for wi, w in enumerate(pick):
        dw = pick[donor_w[wi]]
        for k in range(len(w)):
            donor_tok.append(infos[dw[min(k, len(dw) - 1)]]["token"])
    spd = [float(np.hypot(*np.asarray(x["ego_status"], np.float64)[:2])) if "ego_status" in x else 0.0 for x in ds.data_infos]
    dl = build_dataloader_origin(ds, samples_per_gpu=1, workers_per_gpu=a.workers, dist=False, shuffle=False)
    rec = {k: [] for k in ("tokens", "frame_tokens", "cmd4", "cmd", "modes16", "poses16", "raw16", "resc16", "sel")}
    nd = dict(aligned=0.0, reflected=0.0, occ=0.0, n=0); t0 = time.time(); devc = torch.device("cuda:0")
    with torch.no_grad():
        for i, data in enumerate(dl):
            cap.clear()
            info = ds.data_infos[i]
            if data["img_metas"].data[0][0]["token"] != info["token"]:
                raise RuntimeError(f"순서 불일치 {i}")
            if mode == "teacher":
                diff.set_teacher_field(FG.to_torch(gt.field([donor_tok[i]], [spd[i]]), devc))
            res = dp(return_loss=False, rescale=True, **data)
            if mode == "teacher":
                if diff.teacher_diag is None:
                    raise RuntimeError("교사 잡음 경로 미호출")
                for k in ("aligned", "reflected", "occ"):
                    nd[k] += float(diff.teacher_diag[k].float().mean())
                nd["n"] += 1; diff.teacher_diag = None
            if not info.get("is_eval_frame"):
                continue
            r = res[0]["img_bbox"] if "img_bbox" in res[0] else res[0]
            modes = np.asarray(r["plan_modes"], np.float32)
            raw, resc = cap["raw"][0], cap["resc"][0]
            cmd4, cmd = DF.cmd_group(ds, info, data)
            sel = int(np.argmax(resc))
            if not np.array_equal(modes[sel], np.asarray(r["plan_temp_2hz"], np.float32)):
                raise RuntimeError(f"{info['navsim_token']}: 선택 궤적 불일치")
            rec["tokens"].append(info["navsim_token"]); rec["frame_tokens"].append(info["token"]); rec["cmd4"].append(cmd4); rec["cmd"].append(cmd)
            rec["modes16"].append(modes)
            rec["poses16"].append(np.stack([plan_lidar_to_ego_poses(m, info["lidar2ego"]) for m in modes]))
            rec["raw16"].append(raw); rec["resc16"].append(resc); rec["sel"].append(sel)
            if (len(rec["tokens"])) % 250 == 0:
                el = time.time() - t0
                print(f"[{a.arm} s{a.seed}] 창 {len(rec['tokens'])}/{len(pick)} {el:.0f}s 진단 "
                      f"{ {k: round(v / max(nd['n'], 1), 4) for k, v in nd.items() if k != 'n'} }", flush=True)
    z = {k: np.asarray(v) for k, v in rec.items()}
    for k in ("tokens", "frame_tokens"):
        z[k] = z[k].astype("U64")
    if len(z["tokens"]) != len(pick):
        raise RuntimeError(f"평가 프레임 {len(z['tokens'])} ≠ 창 {len(pick)}")
    np.savez(out / "modes.tmp.npz", **z); os.replace(out / "modes.tmp.npz", out / "modes.npz")
    man = dict(config=CFG, ckpt=CKPT.format(a.seed), arm=a.arm, mode=mode, reflect=refl, direction=dirn, selection=sel_info, n=len(z["tokens"]),
               diag_mean={k: v / max(nd["n"], 1) for k, v in nd.items() if k != "n"}, seconds=time.time() - t0, finished=time.strftime("%F %T"))
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    (out / "DONE").write_text(time.strftime("%F %T"))
    print(f"[완료] {out}: {len(z['tokens'])} 창 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork")
    main()
