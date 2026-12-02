# 신규(2026-11-30): MeanFlow 관문 config CPU 검사 — 6 개 학습 config 적재·모델 빌드, 동결 집합(FreezeParamsHook 규칙 그대로 재현)이
#   두 군에서 같고(mf 는 plan_meanflow.* 만 더), lr 배수 키·길이·시작 가중치가 사전 등록대로인지 확인. 실패하면 0 이 아닌 종료 코드.
import importlib, os, sys
sys.path.insert(0, os.getcwd())
from mmcv import Config
from mmdet.models import build_detector
D = "configs/navsim/v2_teacher/meanflow_20261130"
fail = []
def check(n, c, d=""):
    print(("PASS " if c else "FAIL ") + n + (f"  ({d})" if d else ""), flush=True)
    c or fail.append(n)
sets = {}
for s in (0, 1, 2):
    for arm in ("ctrl", "mf", "gmn"):  # 수정(2026-11-30): 추가 군 gmn(§8)
        c = Config.fromfile(f"{D}/ft_{arm}_s{s}.py")
        if not sets:
            from mmcv.utils import import_modules_from_strings
            import_modules_from_strings(**c.custom_imports)
            importlib.import_module(os.path.dirname(c.plugin_dir).replace("/", "."))
        from projects.mmdet3d_plugin.apis.freeze_params_hook import build_trainable_regex
        ck = f"./results/grpo_navsim_safe_20261116/runs/full_s{s}/final_ema.pth"
        fh = [h for h in c.custom_hooks if h["type"] == "FreezeParamsHook"][0]
        check(f"{arm}_s{s} load_from = ref = GRPO s{s}", c.load_from == ck == fh["ref_checkpoint"] and os.path.exists(ck))
        check(f"{arm}_s{s} 길이 6456·누적 6·lr 2e-6", c.runner.max_iters == 6456 and c.optimizer_config.cumulative_iters == 6 and c.optimizer.lr == 2e-6)
        ok_type = c.model.head.onedecoder_head.type == ("SparseOneDecoder" if arm == "ctrl" else "SparseOneDecoderMeanFlow")
        if arm != "ctrl":
            pm = c.model.head.onedecoder_head.plan_meanflow
            ok_type = ok_type and pm.get("prior_mode", "splat") == ("gmn" if arm == "gmn" else "splat")
        ck_keys = c.optimizer.paramwise_cfg.custom_keys
        check(f"{arm}_s{s} 디코더 형·lr 배수", ok_type and ck_keys.get("plan_refine", {}).get("lr_mult") == 10.0
              and (("plan_meanflow" in ck_keys) == (arm != "ctrl")))
        check(f"{arm}_s{s} plan_sft_key", c.model.head.onedecoder_head.plan_sft_key == "gt_ego_plan_sft_2hz")
        if s == 0:
            m = build_detector(c.model)
            dec = m.head.onedecoder_head
            rx = build_trainable_regex(fh["trainable_regex"], list(dec.operation_order), fh["trainable_ops"])
            names = [n for n, _ in m.named_parameters()]
            tr = {n for n in names if rx.search(n)}
            sets[arm] = (set(names), tr)
            miss_f = [p for p in fh["expect_frozen_prefixes"] if not any(n.startswith(p) for n in names if n not in tr)]
            leak = [n for n in tr if n.startswith(tuple(fh["expect_frozen_prefixes"]))]
            miss_t = [p for p in fh["expect_trainable_prefixes"] if not any(n.startswith(p) for n in tr)]
            check(f"{arm} 동결 기대 접두 검사(hook 과 같은 규칙)", not (miss_f or leak or miss_t), f"{miss_f} {leak[:3]} {miss_t}")
            print(f"     [{arm}] 학습 텐서 {len(tr)} / 전체 {len(names)}")
na, ta = sets["ctrl"]; nm, tm = sets["mf"]
extra = nm - na
check("mf 추가 매개변수 = plan_meanflow.* 뿐이며 모두 학습 대상", all(n.startswith("head.onedecoder_head.plan_meanflow.") for n in extra) and extra <= tm)
check("두 군 학습 집합 같음(plan_meanflow 제외)", (tm - extra) == ta)
ng, tg = sets["gmn"]
check("gmn 군 매개변수·학습 집합 = mf 군과 같음(사전만 다름)", ng == nm and tg == tm)
print("결과:", "모두 통과" if not fail else f"실패 {fail}")
sys.exit(1 if fail else 0)
