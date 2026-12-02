# 수정(2026-11-12): B2D MCMC SFT 준비(기동 전, 독립 검토 2회 전 실행 금지) — 새 파일. 기존 소스·config 는 한 줄도 고치지 않는다.
"""B2D MCMC SFT 전용 등록 모듈(configs/b2d/v2_teacher/stage2/mcmc_sft/*.py 의 custom_imports 가 부른다).

왜 새 클래스인가(기존 파일을 고치지 않는 이유):
  - 학생 체인(scripts/b2d/run_v2_teacher_e3_nuim_20261106.sh)이 아직 1단계를 학습 중이고 이어서 2단계를 새 python 프로세스로 띄운다.
    models/loader/bench2drive/dataset.py·models/decoder/unified_decoder.py 를 고치면 그 2단계가 고친 소스를 읽게 된다.
    여기서는 하위 클래스를 새 이름으로 등록해 SFT config 만 쓰게 한다(2단계·평가 경로 무영향).

(1) Bench2DriveSFTDataset — Bench2DriveDataset + plan_sft_target_file(학습 전용).
    nuScenes 데이터셋(models/loader/nuscenes/dataset.py _load_plan_sft)과 같은 규칙: 정답 파일(tools/mcmc_sft/gen_mcmc_targets_b2d.py 의
    targets_<군>.npz)을 token 으로 찾아 get_ann_info 결과에 'gt_ego_plan_sft_2hz'(시점별 변위 (6,2) float32)를 더한다.
    평가 키 gt_ego_fut_trajs_2hz·마스크는 그대로. test_mode 금지, 스모크 파일 금지, info 의 모든 token 이 파일에 있어야 한다(대체 없음).
    추가 안전장치(B2D 는 정답 궤적을 info 가 아니라 프레임 자세에서 매번 계산하므로): 표본마다 데이터셋이 계산한
    gt_ego_fut_trajs_2hz 가 정답 파일에 함께 저장된 원 GT 변위(gt_disp_2hz, 덤프가 평가 경로에서 받은 값)와 1e-4 m 안에서 같은지 확인하고,
    다르면 예외(정답과 프레임이 어긋난 채 학습하지 않음).
(2) SparseOneDecoderB2DSFT — SparseOneDecoder + plan_sft_key_multi.
    원 클래스의 plan_sft_key 는 plan_anchor_types == [("temp","2hz")] 일 때만 허용된다(다른 묶음이 GT 를 읽어 정답이 섞이므로).
    B2D 는 계획 앵커 묶음이 10 개(temp 5hz·2hz, spat 2m·5m, speed 6 개)이고 평가 출력 plan_temp_2hz 는 ("temp","2hz") 묶음의 회귀값이다.
    이 클래스는 생성 뒤 self.plan_sft_key 를 직접 넣어, get_gt_trajs 가 ("temp","2hz") 묶음 정답만 SFT 키로 읽게 한다
    (원 코드 unified_decoder.py get_gt_trajs 의 분기 그대로 — "speed" 2hz 묶음·spat·5hz·모드 배정 기준(anchor_refer = spat 2m)은 GT 유지).
    매개변수·state_dict 키는 원 클래스와 같다(평가는 원 test config 로 그대로 적재).
"""
import importlib
import os.path as osp
import sys

import numpy as np

_base = "mmdet3d_plugin" if ("mmdet3d_plugin" in sys.modules and "projects.mmdet3d_plugin" not in sys.modules) \
    else "projects.mmdet3d_plugin"
_ds_mod = importlib.import_module(_base + ".models.loader.bench2drive.dataset")
_dec_mod = importlib.import_module(_base + ".models.decoder.unified_decoder")

from mmdet.datasets import DATASETS  # noqa: E402
from mmdet.models import HEADS  # noqa: E402

Bench2DriveDataset = _ds_mod.Bench2DriveDataset
SparseOneDecoder = _dec_mod.SparseOneDecoder


def b2d_token(info):
    """Bench2DriveDataset.get_data_info 의 token 과 같은 식."""
    return info.get("sample_token") or f"{info['folder']}_{info['frame_idx']}"


if "Bench2DriveSFTDataset" not in DATASETS.module_dict:
    @DATASETS.register_module()
    class Bench2DriveSFTDataset(Bench2DriveDataset):
        GT_TOL_M = 1e-4

        def __init__(self, *args, plan_sft_target_file=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.plan_sft_target_file = plan_sft_target_file
            self._plan_sft = None
            self._plan_gt = None
            if plan_sft_target_file is not None:
                self._load_plan_sft(plan_sft_target_file)

        def _load_plan_sft(self, path):
            if self.test_mode:
                raise ValueError("plan_sft_target_file 은 학습 전용 — test_mode 데이터셋에서 쓰지 않는다")
            z = np.load(path, allow_pickle=False)
            if bool(z["smoke"]):
                raise ValueError(f"{path}: 스모크(일부 표본) 생성 결과 — 학습에 쓰지 않는다")
            toks = [str(t) for t in z["token"]]
            sft = np.asarray(z["gt_ego_plan_sft_2hz"], np.float32)
            gtd = np.asarray(z["gt_disp_2hz"], np.float32)
            if sft.shape != (len(toks), 6, 2) or gtd.shape != sft.shape:
                raise ValueError(f"{path}: 모양 {sft.shape} / {gtd.shape}")
            if not (np.isfinite(sft).all() and np.isfinite(gtd).all()):
                raise ValueError(f"{path}: 비유한 값")
            info_toks = [b2d_token(self.data_infos[i]) for i in range(len(self.data_infos))]
            if len(toks) != len(set(toks)) or set(toks) != set(info_toks):
                raise ValueError(f"{path}: token 집합이 {self.ann_file} 와 다르다({len(toks)} vs {len(info_toks)})")
            pos = {t: k for k, t in enumerate(toks)}
            order = np.array([pos[t] for t in info_toks], np.int64)   # 데이터셋 색인 순서(작업자 COW 안전한 배열 하나)
            self._plan_sft = np.ascontiguousarray(sft[order])
            self._plan_gt = np.ascontiguousarray(gtd[order])

        def get_ann_info(self, index):
            res = super().get_ann_info(index)
            if self._plan_sft is not None:
                g = np.asarray(res["gt_ego_fut_trajs_2hz"], np.float64)
                d = float(np.abs(g - self._plan_gt[index]).max())
                if not d <= self.GT_TOL_M:
                    raise RuntimeError(f"색인 {index}(token {b2d_token(self.data_infos[index])}): 데이터셋 GT 2hz 변위가 정답 파일의 "
                                       f"원 GT 와 {d:.3e} m 다르다 — 정답 파일과 info/분할 설정이 어긋남(학습 중단)")
                res["gt_ego_plan_sft_2hz"] = self._plan_sft[index].copy()
            return res


if "SparseOneDecoderB2DSFT" not in HEADS.module_dict:
    @HEADS.register_module()
    class SparseOneDecoderB2DSFT(SparseOneDecoder):
        def __init__(self, *args, plan_sft_key_multi=None, **kwargs):
            if kwargs.get("plan_sft_key") is not None:
                raise ValueError("SparseOneDecoderB2DSFT 는 plan_sft_key 대신 plan_sft_key_multi 를 쓴다")
            super().__init__(*args, **kwargs)
            if plan_sft_key_multi is not None:
                types = [tuple(t) for t in self.plan_anchor_types]
                if ("temp", "2hz") not in types:
                    raise ValueError(f"plan_sft_key_multi 는 ('temp','2hz') 묶음이 있어야 한다: {types}")
                if getattr(self, "plan_splat_loss", None) is not None:
                    raise ValueError("plan_sft_key_multi 와 plan_splat_loss 를 함께 쓰지 않는다(검증 안 됨)")
            self.plan_sft_key = plan_sft_key_multi   # get_gt_trajs 가 ("temp","2hz") 에서만 읽는다(원 코드 분기)
