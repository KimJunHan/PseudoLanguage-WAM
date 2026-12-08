# 교사·학생 동시 실행 벤치(rl/wam_cl/bench_joint.py)의 교사 쪽: 최종 모델 경로(문맥 18 층, v4H 448×896 × N 장)를 소켓 요청마다 1 회 실행.
#   폐쇄루프와 같게 직전 갱신의 현재 영상이 이번 갱신의 이전 영상이 된다(시각 특징 캐시 재사용). 가중치는 v2 fold A(같은 구조)로 대신.
#   --quant: none | lm8 | lm8nd (bench_quant.py 와 같은 정의, 컴파일 포함)
#   (sv 컨테이너, teacher venv) python rl/teacher_lite/joint_teacher.py --socket /tmp/joint.sock --quant lm8nd
import argparse
import json
import os
import sys
import time
from multiprocessing.connection import Listener

VLA = "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"
sys.path.insert(0, VLA); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_teacher_shim as SH  # noqa: E402
B = SH.install(2040)
import sft_common as S  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Qwen2VLForConditionalGeneration  # noqa: E402
from context_engine import ContextEngine  # noqa: E402

CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa")
ap.add_argument("--frames", default="/workspace/sv/rl/teacher_lite/frames")
ap.add_argument("--socket", required=True)
ap.add_argument("--nimg", type=int, default=6)
ap.add_argument("--layer", type=int, default=18)
ap.add_argument("--quant", default="none")
ap.add_argument("--reduce", type=float, default=0.0, help="token_reduce 병합 비율(HiSC 식, 0 = 없음)")
ap.add_argument("--vis_compile", type=int, default=1, help="시각 경로(배치 그래프) torch.compile — fp32 기준 충실도가 원래 bf16 과 같음(bench_quant viscomp)")
a = ap.parse_args()
torch.set_float32_matmul_precision("highest")
m = Qwen2VLForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval()
del m.model.layers[a.layer:]
m.to("cuda")
if a.quant != "none":
    from torchao.quantization import quantize_, int8_dynamic_activation_int8_weight
    flt = (lambda mod, fqn: isinstance(mod, torch.nn.Linear) and "down_proj" not in fqn) if a.quant == "lm8nd" else None
    for L in m.model.layers:
        quantize_(L, int8_dynamic_activation_int8_weight(), **({"filter_fn": flt} if flt else {}))
    torch.set_float32_matmul_precision("highest")
    for L in m.model.layers:
        L.forward = torch.compile(L.forward, dynamic=False)
proc = S.make_processor(a.model, 448 * 896)
E = ContextEngine(m, proc, layer=a.layer, graph=False)
E.vis_compile = bool(a.vis_compile)
sys0 = S.system_text({}, "qwen_default")
meta = json.load(open(os.path.join(a.frames, "meta.json")))
h = a.nimg // 2
cur_all = []
for k in range(len(meta)):
    d = os.path.join(a.frames, f"{k:03d}")
    cur_all.append([Image.open(os.path.join(d, f"cur_{c}.jpg")).convert("RGB").resize((896, 448)) for c in CAMS[:h]])
prompts = [proc.apply_chat_template(S.build_messages(sys0, B.join_prompt(B.build_prompt_parts(4, (0.0, 40.0), (mm["speed"], 0.0, 0.0))), a.nimg),
                                    tokenize=False, add_generation_prompt=True) for mm in meta]
red = dict(ratio=a.reduce, n_prev=h) if a.reduce > 0 else None


def fresh(j):
    """호출 j 의 현재 영상: 프레임 j mod 6 의 사본에 화소 하나만 j 로 바꿔 내용 해시를 새로(폐쇄루프처럼 매번 캐시 미스)."""
    out = []
    for im in cur_all[j % len(cur_all)]:
        c = im.copy(); c.putpixel((0, 0), (j % 256, (j // 256) % 256, 7)); out.append(c)
    return out


CUR = {}


def call(j):
    if j not in CUR:
        CUR[j] = fresh(j)
    if j - 1 not in CUR:
        CUR[j - 1] = fresh(j - 1)
    r = E.run(CUR[j - 1] + CUR[j], prompts[j % len(prompts)], reuse=True, reduce=red)   # 이전 = 직전 호출의 현재(캐시 적중), 현재 = 새 영상
    CUR.pop(j - 2, None)
    CUR[j + 1] = fresh(j + 1)                           # 다음 호출 영상은 미리(CPU, 폐쇄루프에서도 영상은 이미 있음)
    return r


with torch.no_grad():
    t0 = time.time()
    for j in range(4):                                   # 예열·그래프 캡처·컴파일
        call(j)
    print(f"[joint-teacher] 준비 {time.time() - t0:.1f}s quant={a.quant} reduce={a.reduce} vis_compile={a.vis_compile}", flush=True)
    if os.path.exists(a.socket):
        os.remove(a.socket)
    lis = Listener(a.socket, family="AF_UNIX")
    conn = lis.accept()
    j = 4
    while True:
        msg = conn.recv()
        if msg == "stop":
            break
        torch.cuda.synchronize(); t = time.perf_counter()
        r = call(j); j += 1
        torch.cuda.synchronize()
        conn.send(dict(ms=1000 * (time.perf_counter() - t), vis_ms=r["vis_ms"], ctx_ms=r["ctx_ms"], P=int(r["P"]),
                       vis_miss=int(E.stats["vis_miss"]), vis_hit=int(E.stats["vis_hit"])))
    conn.close(); lis.close()
