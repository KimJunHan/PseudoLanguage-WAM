# 수정(2026-11-27): 새 파일 — 설치 없이(torch 2.7.1 + triton 3.3.1) 쓸 수 있는 배치 1 디코드 선형층 커널 비교(교사 LM 층 모양).
#   bf16 F.linear / int8 가중치(채널별 스케일, torch.compile 로 역양자화+GEMV 융합 = gpt-fast 방식) / int4 g128(tinygemm).
#   28 층 × 7 선형을 한 단계로 보고 CUDA Graph 로 잡아 재생 시간을 잰다(호출 오버헤드 제외 = 메모리 대역 한계 비교).
import json, sys, time
import torch
import torch.nn.functional as F

dev = "cuda"
shapes = [(1536, 1536), (256, 1536), (256, 1536), (1536, 1536), (8960, 1536), (8960, 1536), (1536, 8960)]   # q k v o gate up down
NL = 28
torch.manual_seed(0)
Ws = [[(torch.randn(n, k, device=dev, dtype=torch.bfloat16) * 0.02) for n, k in shapes] for _ in range(NL)]


@torch.compile(fullgraph=True, dynamic=False)
def lin8(x, w8, s):
    return F.linear(x, w8.to(x.dtype)) * s


def q8(w):
    s = w.float().abs().amax(1).clamp(min=1e-8) / 127
    return (w.float() / s[:, None]).round().clamp(-127, 127).to(torch.int8), s.to(torch.bfloat16)


def q4(w, gs=128):
    N, K = w.shape
    tq = w.float().reshape(-1, gs)
    mx, mn = tq.amax(1, keepdim=True), tq.amin(1, keepdim=True)
    sc = (mx - mn).clamp(min=1e-6) / 15
    zr = mn + sc * 8
    q = tq.sub(mn).div(sc).round().clamp_(0, 15).to(torch.int32).reshape(N, K)
    sz = torch.cat([sc.reshape(N, -1, 1), zr.reshape(N, -1, 1)], 2).transpose(0, 1).contiguous().to(torch.bfloat16)
    return torch._convert_weight_to_int4pack((q[:, ::2] << 4 | q[:, 1::2]).to(torch.uint8), 8), sz


W8 = [[q8(w) for w in L] for L in Ws]
W4 = [[q4(w) for w in L] for L in Ws]
xs = {k: torch.randn(1, k, device=dev, dtype=torch.bfloat16) for k in (1536, 8960)}


def step(kind):
    out = None
    for l in range(NL):
        for j, (n, k) in enumerate(shapes):
            x = xs[k]
            if kind == "bf16":
                out = F.linear(x, Ws[l][j])
            elif kind == "int8":
                out = lin8(x, *W8[l][j])
            else:
                out = torch._weight_int4pack_mm(x, W4[l][j][0], 128, W4[l][j][1])
    return out


res = {}
for kind in ("bf16", "int8", "int4"):
    t0 = time.time()
    for _ in range(3):
        step(kind)
    torch.cuda.synchronize()
    warm = time.time() - t0
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step(kind)
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(50):
        s = time.time(); g.replay(); torch.cuda.synchronize(); ts.append(time.time() - s)
    ts.sort()
    byts = sum(n * k for n, k in shapes) * NL * {"bf16": 2, "int8": 1, "int4": 0.5}[kind]
    res[kind] = dict(ms_median=round(1000 * ts[len(ts) // 2], 3), ms_min=round(1000 * ts[0], 3), weight_GB=round(byts / 1e9, 3),
                     eff_GBps_min=round(byts / ts[0] / 1e9, 1), warm_compile_s=round(warm, 1))
    print(kind, res[kind], flush=True)
# 정확도(한 층 gate 모양): 역양자화 기준과 커널 출력 차
w = Ws[0][4]; x = xs[1536]
ref = F.linear(x, w).float()
d8 = (lin8(x, *W8[0][4]).float() - ref).norm() / ref.norm()
res["rel_err_vs_bf16_gate"] = dict(int8=round(float(d8), 5),
                                   int4=round(float((torch._weight_int4pack_mm(x, *W4[0][4][:1], 128, W4[0][4][1]).float() - ref).norm() / ref.norm()), 5))
print(json.dumps(res))
json.dump(res, open(sys.argv[1], "w"), indent=1)
