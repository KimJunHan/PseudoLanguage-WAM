# 시각 배치 경로 불일치 원인 분리 (v2, 6 장): 원래 forward 대비 cos — 영상별 그래프 / 배치 MATH 커널 / 배치 기본(flash) / n=1 flash
import os, sys, json
sys.path.insert(0, "/workspace/sv/third_party/PseudoLanguage-WAM/tools/vla_teacher"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b2d_teacher_shim as SH; SH.install(2040)
import sft_common as S, torch
from torch.nn.attention import sdpa_kernel, SDPBackend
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
    ref = torch.stack([E.vis_fwd(ip["pixel_values"].to("cuda", torch.bfloat16), grid_thw=ip["image_grid_thw"].to("cuda")) for ip in ips]).float()
    def batched(n, backend=None):
        vg = CE._VisBatchGraph(E, g, n, shape) if backend is None else None
        if backend is not None:
            with sdpa_kernel(backend): vg = CE._VisBatchGraph(E, g, n, shape)
        outs = []
        for s0 in range(0, 6, n):
            for j in range(n): vg.pv[j].copy_(ips[s0 + j]["pixel_values"].to("cuda", torch.bfloat16))
            vg.graph.replay(); outs.append(vg.out.clone())
        return torch.cat(outs).float()
    res = {"batch6_default": batched(6), "batch6_math": batched(6, SDPBackend.MATH), "batch6_effic": batched(6, SDPBackend.EFFICIENT_ATTENTION), "n1_default": batched(1)}
for k, v in res.items():
    cs = torch.nn.functional.cosine_similarity(v, ref, dim=-1)
    print(json.dumps(dict(variant=k, cos_mean=round(float(cs.mean()), 6), cos_min=round(float(cs.min()), 6), maxabs=round(float((v - ref).abs().max()), 3), refmax=round(float(ref.abs().max()), 1))), flush=True)
