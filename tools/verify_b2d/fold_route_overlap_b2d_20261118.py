# 수정(2026-11-18): 새 파일 — 평가 경로 xml(인자 2) waypoint(2 m 보간)와 fold 별 교사 SFT 학습 clip(train.F − holdout.F) 자차 궤적(0.5 s 간격) 사이 공간 겹침. 사용: python <이 파일> <out.json> <routes.xml>
# Dev10 경로 waypoint 와 fold 별 교사 학습 clip 자차 궤적의 공간 겹침
import json, gzip, os, re, math, sys, collections
import numpy as np
import xml.etree.ElementTree as ET
R='/home1/irteam/data-vol1/src/HiP-AD_refactor'
f=json.load(open(f'{R}/data/vla_teacher/b2d/fold_split_b2d_kf2hz.json'))
r=ET.parse(sys.argv[2]).getroot()
dev=[]
for x in r.iter('route'):
    P=np.array([(float(p.get('x')),float(p.get('y'))) for p in x.iter('position')])
    # 2 m 간격으로 보간
    pts=[P[0]]
    for a,b in zip(P,P[1:]):
        n=max(1,int(np.linalg.norm(b-a)//2)); pts+= [a+(b-a)*k/n for k in range(1,n+1)]
    dev.append((x.get('id'),x.get('town'),np.array(pts)))
towns={d[1] for d in dev}
def town(c): return re.search(r'_(Town\d+\w*?)_Route',c).group(1)
out={}
for F in 'AB':
    ho=set(f['holdout'][F]['scenes']); tr=[c for c in f['train'][F]['scenes'] if c not in ho]
    traj=collections.defaultdict(list)
    for c in tr:
        t=town(c)
        if t not in towns: continue
        d=f'{R}/data/bench2drive/v1/{c}/anno'
        fs=sorted(os.listdir(d))[::5]
        for fn in fs:
            j=json.load(gzip.open(f'{d}/{fn}'))
            traj[t].append((j['x'],j['y'],c))
    res=[]
    for rid,t,pts in dev:
        T=np.array([(a,b) for a,b,_ in traj[t]]); names=[c for _,_,c in traj[t]]
        for sgn in (1,):
            dmin=np.sqrt(((pts[:,None,:]-T[None,:,:])**2).sum(-1))
            m=dmin.min(1); idx=dmin.argmin(1)
        frac5=float((m<5).mean()); frac10=float((m<10).mean())
        clips=sorted({names[i] for i,mm in zip(idx,m) if mm<5})
        res.append(dict(route=rid,town=t,n_pts=len(pts),frac_within5m=round(frac5,3),frac_within10m=round(frac10,3),median_m=round(float(np.median(m)),1),clips_within5m=clips))
        pass #print(F,rid,t,len(pts),round(frac5,3),round(frac10,3),round(float(np.median(m)),1),len(clips),flush=True)
    out[F]=res
json.dump(out,open(sys.argv[1],'w'),indent=1,ensure_ascii=False)
