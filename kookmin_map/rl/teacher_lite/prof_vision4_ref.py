# CPU fp32 시각 기준 (prof_vision4 용): CUDA_VISIBLE_DEVICES= 로 실행
import os, sys
sys.path.insert(0, "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher")
import b2d_teacher_shim as SH; SH.install(2040)
import sft_common as S, torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration
M = "/workspace/sv/laq_ckpts/results/vla_teacher/b2d/b2d_merged_foldA_qa"; FR = "/workspace/sv/rl/teacher_lite/frames"
CAMS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT")
torch.set_num_threads(16)
vis = Qwen2VLForConditionalGeneration.from_pretrained(M, torch_dtype=torch.float32, attn_implementation="sdpa").visual.eval()
proc = S.make_processor(M, 200 * 28 * 28)
ips = [proc.image_processor(images=[Image.open(f"{FR}/000/cur_{c}.jpg").convert("RGB")], return_tensors="pt") for c in CAMS]
with torch.no_grad():
    ref = torch.cat([vis(ip["pixel_values"].float(), grid_thw=ip["image_grid_thw"]) for ip in ips])
os.makedirs("/workspace/sv/rl/teacher_lite/results_ctx", exist_ok=True)
torch.save(ref, "/workspace/sv/rl/teacher_lite/results_ctx/vis_ref32.pt"); print("ref", ref.shape)
