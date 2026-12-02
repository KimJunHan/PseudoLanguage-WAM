# 신규(2026-12-01): §7(b) — nuScenes train 부분집합 기록(dump.pt)에서 모드별 L2·충돌·학생 splat P·cls 를 뽑아 npz 로(재추론 없음, val 미사용).
"""gate_future_rescore.py 와 같은 정의(single_coll, GT 자차 충돌 시점 제외, rescore_splat 의 _splat_last_P, 시드별 selection.json 의 σ_v·λ).
표본 = fut 있음 그리고 gt_mask 모두 참. 산출 results/teacher_splat_mf_20261201/nusc_s{s}.npz.
사용(hipad 환경): source /home1/irteam/data-vol1/hipad_env.sh && python tools/navsim/teacher_splat_mf/nusc_prep.py
"""
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)
DUMPS = [f"results/eval_prevfinal_m{s}_ema_det_sel/splat_rescore_trainsel" for s in (0, 1, 2)]
CONFIG = "configs/nuscenes/v2_teacher/stage2/test_e3_nuim.py"


def main():
    import torch
    torch.set_num_threads(4)
    from mmcv.utils import build_from_cfg
    from mmdet.core.bbox.builder import BBOX_CODERS
    from tools.eval_nusc_planning import single_coll
    from tools.select_splat_rescore import _setup
    cfg = _setup(CONFIG)
    pdcfg = dict(cfg.model.head.onedecoder_head.plan_decoder)
    pdcfg.update(rescore_mode="box", splat_sigma_v=None, splat_penalty=None)
    pd = build_from_cfg(pdcfg, BBOX_CODERS)
    infos = pickle.load(open(os.path.join(ROOT, "data/infos/nuscenes_infos_train.pkl"), "rb"))["infos"]
    for s, dp in enumerate(DUMPS):
        dump = torch.load(os.path.join(dp, "dump.pt"), map_location="cpu", weights_only=False)
        ch = json.load(open(os.path.join(dp, "selection.json")))["choice"]
        sv, lam = ch["splat_sigma_v"], ch["splat_penalty"]
        n_all = len(dump["samples"]); nofut = sum(x["fut"] is None for x in dump["samples"])
        S = [x for x in dump["samples"] if x["fut"] is not None and bool(np.all(x["gt_mask"]))]
        toks, scn, CLS, REG, L2, COL, PS = [], [], [], [], [], [], []
        with torch.no_grad():
            for x in S:
                r = x["cmd_rec"]
                cls, reg = r["cls"][None].float(), r["reg"][None, :, :6].float()
                gt = torch.as_tensor(x["gt"]).float()
                gc = single_coll(gt, x["fut"])
                COL.append(torch.stack([(single_coll(reg[0, k].clone(), x["fut"]) & ~gc).float() for k in range(reg.shape[1])]).numpy())
                L2.append(torch.sqrt(((reg[0] - gt[None]) ** 2).sum(-1)).numpy())
                if r["conf"].numel():
                    pd.rescore_splat(cls.clone(), reg, r["mcls"][None], r["mreg"][None], r["anchors"][None], r["conf"][None], sigma_v=sv, penalty=lam)
                    PS.append(pd._splat_last_P[0].numpy())
                else:
                    PS.append(np.zeros(reg.shape[1], np.float32))
                CLS.append(cls[0].numpy()); REG.append(reg[0].numpy())
                assert infos[x["idx"]]["token"] == x["token"]
                toks.append(x["token"]); scn.append(infos[x["idx"]]["scene_token"])
        np.savez(os.path.join(ROOT, f"results/teacher_splat_mf_20261201/nusc_s{s}.npz"), tokens=np.array(toks), scene=np.array(scn),
                 cls=np.stack(CLS), reg=np.stack(REG), L2=np.stack(L2), COL=np.stack(COL), PS=np.stack(PS),
                 counts=json.dumps(dict(n_all=n_all, no_fut=nofut, kept=len(S), dropped_gtmask=n_all - nofut - len(S))))
        print(f"s{s}: 전체 {n_all}, fut 없음 {nofut}, gt_mask 부분 {n_all - nofut - len(S)}, 사용 {len(S)}", flush=True)


if __name__ == "__main__":
    main()
