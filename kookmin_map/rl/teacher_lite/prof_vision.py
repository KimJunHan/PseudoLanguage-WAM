# 시각 경로 분해: CPU 전처리(HF image_processor) vs GPU 인코더(그래프) — 6 장(새 프레임) 기준
import os, sys, time, json
sys.path.insert(0, "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_teacher_shim as SH; SH.install(2040)
import sft_common as S, torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration
from context_engine import ContextEngine
M = "/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa"; FR = "/workspace/sv/rl/teacher_lite/frames"
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
model = Qwen2VLForConditionalGeneration.from_pretrained(M, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
del model.model.layers[18:]
for geom, mp, size in (("v2", 200 * 28 * 28, None), ("v4h", 448 * 896, (896, 448))):
    proc = S.make_processor(M, mp); E = ContextEngine(model, proc)
    for k in range(4):
        ims = [Image.open(f"{FR}/{k:03d}/cur_{c}.jpg").convert("RGB") for c in CAMS]
        if size: ims = [im.resize(size) for im in ims]
        t0 = time.perf_counter(); keys = list(E.pool.map(E._key, ims)); t1 = time.perf_counter()
        ips = list(E.pool.map(lambda im: proc.image_processor(images=[im], return_tensors="pt"), ims)); t2 = time.perf_counter()
        ips1 = [proc.image_processor(images=[im], return_tensors="pt") for im in ims]; t3 = time.perf_counter()
        torch.cuda.synchronize(); t4 = time.perf_counter()
        with torch.no_grad():
            fs = [E._encode(ip["pixel_values"].to("cuda", torch.bfloat16), ip["image_grid_thw"][0]) for ip in ips]
        torch.cuda.synchronize(); t5 = time.perf_counter()
        print(json.dumps(dict(geom=geom, k=k, grid=ips[0]["image_grid_thw"][0].tolist(), hash_ms=round(1000*(t1-t0),1), prep_pool_ms=round(1000*(t2-t1),1),
              prep_serial_ms=round(1000*(t3-t2),1), enc_graph_ms=round(1000*(t5-t4),1))), flush=True)
    E.vgraphs.clear(); torch.cuda.empty_cache()
