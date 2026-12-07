# fp32 기준 대비: 원래 bf16 forward 와 배치 bf16 경로의 오차가 같은 크기인지 (6 장, v2)
import os, sys, json, copy
sys.path.insert(0, "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_teacher_shim as SH; SH.install(2040)
import sft_common as S, torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration
import context_engine as CE
torch.set_float32_matmul_precision("highest")
M = "/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa"; FR = "/workspace/sv/rl/teacher_lite/frames"
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
model = Qwen2VLForConditionalGeneration.from_pretrained(M, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
del model.model.layers[18:]
proc = S.make_processor(M, 200 * 28 * 28); E = CE.ContextEngine(model, proc, log=lambda *a: None)
ims = [Image.open(f"{FR}/000/cur_{c}.jpg").convert("RGB") for c in CAMS]
ips = [proc.image_processor(images=[im], return_tensors="pt") for im in ims]
g = tuple(ips[0]["image_grid_thw"][0].tolist()); shape = ips[0]["pixel_values"].shape
with torch.no_grad():
    ref32 = torch.load("/workspace/sv/rl/teacher_lite/results_ctx/vis_ref32.pt").cuda()   # prof_vision4_ref.py (CPU fp32)
    ref16 = torch.cat([E.vis_fwd(ip["pixel_values"].to("cuda", torch.bfloat16), grid_thw=ip["image_grid_thw"].to("cuda")) for ip in ips]).float()
    vg = CE._VisBatchGraph(E, g, 6, shape)
    for j in range(6): vg.pv[j].copy_(ips[j]["pixel_values"].to("cuda", torch.bfloat16))
    vg.graph.replay(); b16 = vg.out.reshape(-1, vg.out.shape[-1]).float().clone()
for k, v in (("orig_bf16", ref16), ("batch_bf16", b16)):
    cs = torch.nn.functional.cosine_similarity(v, ref32, dim=-1)
    print(json.dumps(dict(variant=k + " vs fp32", cos_mean=round(float(cs.mean()), 6), cos_p01=round(float(cs.quantile(0.01)), 4), cos_min=round(float(cs.min()), 6), maxabs=round(float((v - ref32).abs().max()), 3))), flush=True)
