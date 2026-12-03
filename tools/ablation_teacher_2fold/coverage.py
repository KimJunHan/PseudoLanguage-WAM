# 수정(2026-12-03): 새 파일 — ablation 실험 1 생성 범위(교사별 고유 token 수) 출력.
import json,glob,sys
D='/home1/irteam/data-vol1/src/HiP-AD/results/ablation_teacher_2fold_20261203/gen/'
out=[]
for T in 'AB':
    s=set()
    for p in glob.glob(D+f'teacher_{T}_*.jsonl'):
        for l in open(p):
            try: s.add(json.loads(l)['token'])
            except Exception: pass
    out.append(len(s))
print(*out)
