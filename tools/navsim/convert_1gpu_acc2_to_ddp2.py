# 수정(2026-11-10): 사용자 결정 "권장안대로 진행하자" — GPU0 1 GPU(배치 32 × 누적 2) 1단계 학습을 GPU1+3 DDP2(배치 32 × 누적 1)로 이어 학습.
#   1 GPU 런의 iter 는 micro-iter(누적 2 = step 1), DDP2 32 × 1 런의 iter 는 step 이다 → iter_<N>.pth(N 짝수) 를 iter_<N/2>.pth 로 바꾼다.
#   바꾸는 것: meta.iter(N-1 → N/2-1), 파일 이름 N → N/2, EMA 사이드카의 iter(N → N/2)·update_every(2 → 1). n_updates(step 수)·가중치·옵티마이저 상태
#   (AdamW step 수 = optimizer step 수)는 그대로다. meta.epoch 은 그대로(실측 1; IterBasedRunner 는 train() 에서 data_loader.epoch 로 덮어쓰고 by_epoch=False 라 쓰이지 않음 — 검토 수정). lr 은 runner.iter / max_iters 로 계산되어 같은 step 의 값이 된다.
#   사용: convert_1gpu_acc2_to_ddp2.py <1gpu work_dir> <N> <새 work_dir>
import os, sys, torch
src, n, dst = sys.argv[1], int(sys.argv[2]), sys.argv[3]
assert n % 2 == 0, "누적 2 경계(짝수 iter) 체크포인트만"
m = n // 2
os.makedirs(dst, exist_ok=False)
c = torch.load(f"{src}/iter_{n}.pth", map_location="cpu")
assert c["meta"]["iter"] == n - 1, c["meta"]["iter"]
c["meta"]["iter"] = m - 1
c["meta"]["converted_from"] = dict(path=f"{src}/iter_{n}.pth", iter=n, rule="1gpu batch32 acc2 -> ddp2 batch32 acc1, iter//2")
torch.save(c, f"{dst}/iter_{m}.pth")
e = torch.load(f"{src}/ema_iter_{n}.pth", map_location="cpu")
assert e["iter"] == n and e["update_every"] == 2 and e["n_updates"] == m, (e["iter"], e["update_every"], e["n_updates"])
e["iter"], e["update_every"] = m, 1
torch.save(e, f"{dst}/ema_iter_{m}.pth")
print(f"iter_{n} -> {dst}/iter_{m}.pth (meta.iter {m-1}, epoch {c['meta']['epoch']}), ema n_updates {e['n_updates']}")
