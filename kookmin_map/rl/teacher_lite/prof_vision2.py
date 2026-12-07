# 시각 경로 비교: 영상별 그래프(기존) vs 같은 grid 배치 그래프(flash SDPA) — 시간 ms, 특징 cos
import os, sys, time, json
sys.path.insert(0, "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_teacher_shim as SH; SH.install(2040)
import sft_common as S, torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration
from context_engine import ContextEngine
torch.set_float32_matmul_precision("highest")
M = "/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa"; FR = "/workspace/sv/rl/teacher_lite/frames"
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
model = Qwen2VLForConditionalGeneration.from_pretrained(M, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
del model.model.layers[18:]
def ms(f):
    torch.cuda.synchronize(); t = time.perf_counter(); r = f(); torch.cuda.synchronize(); return r, round(1000 * (time.perf_counter() - t), 1)
for geom, mp, size in (("v2", 200 * 28 * 28, None), ("v4h", 448 * 896, (896, 448))):
    proc = S.make_processor(M, mp)
    E1 = ContextEngine(model, proc, vis_batch=False, log=lambda *a: None); E2 = ContextEngine(model, proc, vis_batch=True, log=lambda *a: None)
    for k in range(4):
        ims = [Image.open(f"{FR}/{k:03d}/cur_{c}.jpg").convert("RGB") for c in CAMS]
        if size: ims = [im.resize(size) for im in ims]
        E1.vcache.clear(); E2.vcache.clear()
        if k == 0: E1.vision(ims, reuse=False); E2.vision(ims, reuse=False)   # 캡처
        (f1, g1), t1 = ms(lambda: E1.vision(ims, reuse=False))
        (f2, g2), t2 = ms(lambda: E2.vision(ims, reuse=False))
        cs = torch.nn.functional.cosine_similarity(f1.float(), f2.float(), dim=-1)
        print(json.dumps(dict(geom=geom, k=k, tokens=int(f1.shape[0]), per_image_ms=t1, batch_ms=t2, cos_mean=round(float(cs.mean()), 6), cos_min=round(float(cs.min()), 6),
                              same_grid=bool(torch.equal(g1, g2)))), flush=True)
    E1.vgraphs.clear(); E2.vbgraphs.clear(); del E1, E2; torch.cuda.empty_cache()
