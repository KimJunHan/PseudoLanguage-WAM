# 학생(LaQ-AD) 폐쇄루프 경량화 — 재학습 없음, 가중치·연산 그대로.
#   (1) 주기 낮추기(10/4/2 Hz): 폐쇄루프 디코더는 20 Hz 틱을 시간 뱅크 10 개(close_loop_hz 20 // open_loop_hz 2)에 돌려 넣어
#       각 뱅크가 0.5 s 간격 프레임만 본다(unified_decoder.init_instance_bank_list, 학습 시간 간격과 같음). 뱅크끼리 상태를 주고받지 않으므로
#       P(=2·5·10) 틱마다만 추론하고 뱅크 번호를 원래대로(run_step += P) 두면 추론 틱 출력은 20 Hz 판과 비트 동일(check_student_graph.py).
#       사이 틱은 직전 계획을 그대로 쓴다(PID 는 매 틱 그대로, Decimate 설명 참고).
#   (2) CUDA Graph: 저장소 tools/latency/student_fast.py(FastStudent, 서버 torch 2.x·개방루프용)를 그대로 가져와 폐쇄루프·torch 1.13 에
#       맞춘 하위 클래스. 프레임 전체(백본+넥+디코더 6 층+뱅크 갱신)를 그래프 하나로 캡처·replay → 파이썬 커널 띄우기(~6,500 개/프레임) 제거.
#       deformable_aggregation 확장(원본·결정적 판 모두)은 이미 현재 스트림에 커널을 올리므로 그대로 캡처된다(별도 확장 불필요).
#       후처리(post_process)는 원본 함수를 eager 로(그래프 출력 버퍼를 읽음).
#   설치: wam_cascade_agent.setup 이 WAM_STUDENT_HZ=10 / WAM_STUDENT_GRAPH=1 일 때 install(agent).
import os
import sys
import types

import numpy as np
import torch

_WAM = "/workspace/sv/third_party/PseudoLanguage-WAM"

# --- torch 1.13 에는 torch.library.custom_op 가 없다: student_fast 의 daf_op 정의만 통과시키는 대체(이 경로에서는 호출하지 않음)
if not hasattr(torch.library, "custom_op"):
    def _custom_op(name, mutates_args=()):
        def deco(f):
            f.register_fake = lambda g: g
            return f
        return deco
    torch.library.custom_op = _custom_op
sys.path.insert(0, os.path.join(_WAM, "tools", "latency"))
import student_fast as SF  # noqa: E402


def _install_fmf_only(det):
    """student_fast.install_global_patches 중 feature_maps_format(동기화 없는 판)만. DAF 는 원본 확장 그대로(현재 스트림)."""
    if getattr(SF, "_CL_FMF", False):
        return
    od = det.head.onedecoder_head
    for mod in {SF._module_of(det), SF._module_of(od.ego_instance_bank), SF._module_of(od.plan_instance_bank)}:
        mod.feature_maps_format = SF._FMF(mod.feature_maps_format)
    SF._CL_FMF = True


_ORIG_RPOW = torch.Tensor.__rpow__


def _rpow_nosync(self, other):
    """torch 1.13 Tensor.__rpow__ 는 torch.tensor(other, device=…) ** self (H2D 복사 → 캡처 불가). 캡처 구간에서만 pow(스칼라, 텐서)로."""
    if SF._Active.on and isinstance(other, (int, float)):
        return torch.pow(other, self)
    return _ORIG_RPOW(self, other)


torch.Tensor.__rpow__ = _rpow_nosync


class ClGraphStudent(SF.FastStudent):
    """폐쇄루프판: 뱅크 10 개(0.5 s 간격, close_loop_hz // open_loop_hz)를 '슬롯' 상태로 들고, 뱅크 객체 1 벌의 고정 버퍼에
    호출마다 해당 슬롯 상태를 넣고 replay 한 뒤 꺼낸다. 주기 P(=20/학생 Hz) 마다 호출되면 슬롯 = 호출 번호 mod (10/P) 이고
    원래 모델의 뱅크 번호(run_step mod 10)와 같은 프레임 묶음이 된다. 각 슬롯의 첫 프레임(빈 뱅크)은 원본 eager.
    호출: (return_loss=False, rescale=True, **kwargs) — 에이전트 self.model 과 같은 모양."""

    def __init__(self, model, period=2, use_graph=True, plan_only=False):
        od = model.head.onedecoder_head
        self.__dict__["plan_only"] = plan_only
        assert od.with_close_loop
        nb = od.close_loop_bank_length or od.close_loop_hz // od.open_loop_hz
        assert nb % period == 0, (nb, period)
        self.__dict__["model"] = model
        self.nslot = nb // period
        od.close_loop_bank_length = 1
        od.init_instance_bank_list()
        for n in ("det", "map", "ego", "plan"):          # 목록의 깊은 복사본 대신 원래 뱅크 객체(빈 상태라 같음) → FastStudent 패치 대상과 일치
            setattr(od, f"{n}_instance_bank_list", [getattr(od, f"{n}_instance_bank")])
        self.banks = [od.det_instance_bank, od.map_instance_bank, od.ego_instance_bank, od.plan_instance_bank]
        self.pristine = [dict(vars(b)) for b in self.banks]   # 빈 뱅크 속성(첫 프레임 eager 용)
        self.slots = [None] * self.nslot
        self.k = 0
        SF._GLOBAL_PATCHED = True                       # FastStudent 의 DAF 교체(별도 확장)를 막는다 — FMF 만
        _install_fmf_only(model)
        super().__init__(model, post_graph=False, use_graph=use_graph, verbose=True)

    def _check_supported(self):
        od, det = self.od, self.det
        if det.reset_bank_on_scene_change:
            raise NotImplementedError("reset_bank_on_scene_change=True 미지원")
        if det.bev_encoders is not None:
            raise NotImplementedError("bev_encoders 미지원")
        if od.qwen_token_attn is None or od.qwen_token_attn.route_type_ids is not None:
            raise NotImplementedError("route_segs 미지원")
        assert od.bank_length == 1, od.bank_length

    # ---------------------------------------------------------------- 입력 버퍼(폐쇄루프 kwargs 그대로)
    _SKIP = ("img_metas", "qwen_hidden", "qwen_mask", "qwen_type", "img")

    def _alloc(self, data):
        metas, t = self._unwrap(data)
        self._host_checks(t)
        dev = self.dev
        S = {}
        self.static_metas_keys = tuple(k for k, v in t.items() if torch.is_tensor(v) and k not in self._SKIP)
        for k in self.static_metas_keys + ("img", "qwen_hidden", "qwen_type"):
            S[k] = torch.empty_like(t[k], device=dev)
        S["T_det"] = torch.empty((1, 4, 4), dtype=torch.float32, device=dev)
        S["T_map"] = torch.empty((1, 4, 4), dtype=torch.float32, device=dev)
        S["same_scene"] = torch.empty((1,), dtype=torch.bool, device=dev)
        S["prev_ts"] = self.od.det_instance_bank.metas["timestamp"].detach().clone()
        self.S = S
        self.state = []
        for obj, attr in self._state_attrs():
            v = getattr(obj, attr)
            if not torch.is_tensor(v):
                v = torch.tensor(v, device=dev, dtype=torch.long)
            buf = v.detach().clone()
            setattr(obj, attr, buf)
            self.state.append((obj, attr, buf))
        for b in (self.od.det_instance_bank, self.od.ego_instance_bank, self.od.plan_instance_bank):
            b.metas = {"timestamp": S["prev_ts"]}

    def _stage(self, data):
        metas, t = self._unwrap(data)
        self._host_checks(t)
        S = self.S
        for k in self.static_metas_keys + ("img", "qwen_hidden", "qwen_type"):
            S[k].copy_(t[k], non_blocking=False)
        prev = self.prev_metas
        T_det = np.stack([x["T_global_inv"] @ prev[i]["T_global"] for i, x in enumerate(metas)])
        T_map = np.stack([x["T_global_inv"] @ np.asarray(prev[i]["T_global"]) for i, x in enumerate(metas)])
        same = [(a is None or b is None or a == b) for a, b in
                zip([m.get("scene_token") for m in metas], [m.get("scene_token") for m in prev])]
        S["T_det"].copy_(torch.tensor(T_det, dtype=torch.float32))
        S["T_map"].copy_(torch.tensor(T_map, dtype=torch.float32))
        S["same_scene"].copy_(torch.tensor(same, dtype=torch.bool))
        self.cur_metas = metas
        return metas

    def _core(self):
        S = self.S
        det = self.det
        img = S["img"]
        feature_maps = det.extract_feat(img)
        data = {"img_metas": self.cur_metas_static}
        for k in self.static_metas_keys:
            data[k] = S[k]
        data["qwen_hidden"] = S["qwen_hidden"].squeeze(1).to(dtype=torch.bfloat16)   # detector._maybe_load_qwen_cache 와 같음
        data["qwen_mask"] = None
        data["qwen_type"] = S["qwen_type"].squeeze(1).long()
        model_outs = det.head(img, feature_maps, data)
        for obj, attr, buf in self.state:
            new = getattr(obj, attr)
            if new is not buf:
                buf.copy_(new)
                setattr(obj, attr, buf)
        S["prev_ts"].copy_(S["timestamp"])
        for b in (self.od.det_instance_bank, self.od.ego_instance_bank, self.od.plan_instance_bank):
            b.metas = {"timestamp": S["prev_ts"]}
        return model_outs, None

    def _assemble_eager_post(self, model_outs, metas):
        data = {k: self.S[k] for k in self.static_metas_keys}
        data["img_metas"] = metas
        if self.plan_only:
            # 폐쇄루프 제어가 쓰는 출력은 계획(plan_speed_5hz·plan_spat_2m)뿐 — 검출·지도·움직임 decode(지도 벡터별 .cpu() 등)는 건너뛴다.
            #   계획 decode 는 원본 onedecoder_head.post_process 의 plan 가지와 같은 호출(값 동일). 시각화를 켜면 쓰지 말 것.
            det_o, map_o, ego_o, plan_o, motion_o = model_outs
            plan_result = self.od.plan_decoder.decode(ego_o, det_o, motion_o, plan_o, data)
            return [{"img_bbox": dict(plan_result[0])}]
        results = self.det.head.post_process(model_outs, data)
        output = []
        for result in results:
            out_dict = {}
            if "metric_results" in result:
                out_dict["metric_results"] = result.pop("metric_results")
            out_dict["img_bbox"] = result
            output.append(out_dict)
        return output

    # ---------------------------------------------------------------- 슬롯(뱅크 번호) 상태 교체
    def _save_graph_slot(self, j):
        self.slots[j] = dict(kind="graph", bufs=[buf.clone() for _, _, buf in self.state], prev_ts=self.S["prev_ts"].clone(),
                             prev_metas=self.prev_metas)

    def _load_graph_slot(self, j):
        sl = self.slots[j]
        if sl["kind"] == "eager":                      # 첫 프레임만 eager 로 지난 슬롯: 뱅크 속성 → 버퍼
            for (obj, attr, buf) in self.state:
                v = sl["vars"][self.banks.index(obj)][attr]
                buf.copy_(v if torch.is_tensor(v) else torch.tensor(v, device=self.dev, dtype=buf.dtype))
            self.S["prev_ts"].copy_(sl["vars"][0]["metas"]["timestamp"])
        else:
            for (_, _, buf), v in zip(self.state, sl["bufs"]):
                buf.copy_(v)
            self.S["prev_ts"].copy_(sl["prev_ts"])
        self.prev_metas = sl["prev_metas"]

    def __call__(self, *a, return_loss=False, rescale=True, **data):
        assert not a and not return_loss
        j = self.k % self.nslot
        self.k += 1
        if self.slots[j] is None:                        # 이 슬롯 첫 프레임: 빈 뱅크로 원본 eager
            assert not self._built
            for b, v in zip(self.banks, self.pristine):
                b.__dict__.update(v)
            with torch.no_grad():
                out = self.dp(return_loss=False, rescale=True, **data)
            metas, _ = self._unwrap(data)
            self.slots[j] = dict(kind="eager", vars=[dict(vars(b)) for b in self.banks], prev_metas=metas)
            return out
        if not self._built:
            sl = self.slots[j]
            for b, v in zip(self.banks, sl["vars"]):
                b.__dict__.update(v)
            self.prev_metas = sl["prev_metas"]
            self._build(data)
            self._built = True
        else:
            self._load_graph_slot(j)
        out = self._run_timed(data) if os.environ.get("SG_TIMING") else self._run(data)
        self._save_graph_slot(j)
        return out

    def _run_timed(self, data):
        import time
        T = self.__dict__.setdefault("tparts", {"stage": [], "replay": [], "post": []})
        torch.cuda.synchronize(); t0 = time.perf_counter()
        metas = self._stage(data); self.cur_metas_static = metas
        torch.cuda.synchronize(); t1 = time.perf_counter()
        self.graph.replay(); model_outs, _ = self.g_out
        torch.cuda.synchronize(); t2 = time.perf_counter()
        out = self._assemble_eager_post(model_outs, metas)
        torch.cuda.synchronize(); t3 = time.perf_counter()
        self.prev_metas = metas
        T["stage"].append(1000 * (t1 - t0)); T["replay"].append(1000 * (t2 - t1)); T["post"].append(1000 * (t3 - t2))
        return out

    def __getattr__(self, n):
        if n == "model":
            raise AttributeError(n)
        return getattr(self.__dict__["model"], n)


class Decimate:
    """학생 20/P Hz 추론: P 번째 틱마다만 학생을 돌리고(eager 면 run_step 을 P 만큼 전진 → 뱅크 번호가 원래와 같음),
    그 사이 틱은 직전 출력의 계획을 그대로 쓴다(PID 는 매 틱 현재 속도로 계산). 계획은 매 추론마다 자차 원점으로 다시 잡힌 경로라
    자차 기준으로 거의 정지해 있다: 폐쇄루프 기록(rec1)에서 0.5 s 묵힌 계획과 새 계획의 앞 4 점 차이는 그대로 두면 공간 0.42 m·시간 0.27 m,
    GPS·나침반 SE(2) 로 옮겨 다시 뽑으면 0.86 m·0.96 m(GPS 횡 흔들림 포함)라 옮기지 않는다. 틱 판단은 agent.stu_skip()."""

    def __init__(self, inner, agent, period, od=None):
        self.__dict__.update(_m=inner, _agent=agent, _P=period, _od=od, _last=None)

    def __call__(self, *a, **kw):
        if not self._agent.stu_skip() or self._last is None:
            o = self._m(*a, **kw)
            if self._od is not None:
                self._od.run_step += self._P - 1
            self.__dict__["_last"] = o
            return o
        log = getattr(self._agent, "teacher_age_log", None)
        if log and log[-1][3]:
            raise RuntimeError(f"교사 갱신 틱(step {log[-1][0]})이 학생 건너뛰기 틱이다 — 주기 {self._P} 가 10 틱 갱신과 어긋남")
        bb = self._last[0]["img_bbox"]
        return [{"img_bbox": dict(bb)}]

    def __getattr__(self, n):
        return getattr(self._m, n)

    def __setattr__(self, n, v):
        setattr(self._m, n, v)


def install(agent):
    """agent.model = stage_timer._TimedModel(_TeacherInjectingModel(실제 학생)) 의 실제 학생 자리를 바꾼다.
    agent.stu_skip(): 이번 틱(run_step 호출 번호 agent._stu_k)이 추론을 건너뛰는 틱인가."""
    hz = int(os.environ.get("WAM_STUDENT_HZ", "20"))
    graph = os.environ.get("WAM_STUDENT_GRAPH", "0") == "1"
    assert 20 % hz == 0 and 10 % (20 // hz) == 0, "학생 주파수는 20/10/4/2 Hz(0.5 s 뱅크 간격과 맞아야 출력이 원래와 같다)"
    P = 20 // hz
    agent._stu_P = P
    agent.stu_skip = lambda: P > 1 and getattr(agent, "_stu_k", 0) % P != 0
    inj = agent.model.__dict__.get("_m", agent.model)
    assert type(inj).__name__ == "_TeacherInjectingModel", type(inj)
    m = inj._model
    od = None
    if graph:
        m = ClGraphStudent(m, period=P, plan_only=not getattr(agent, "is_visualize", True))
    else:
        od = m.head.onedecoder_head
    if P > 1 or graph:
        m = Decimate(m, agent, P, od)
    inj._model = m
    print(f"[student-graph] 학생 {hz} Hz, CUDA Graph {graph}", flush=True)
