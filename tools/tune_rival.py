"""How sure must a never-taught name be before it casts doubt on a taught one? Calibration photos of known species only: the lowest limit that costs fewer than 3 in 100 right names on clean photos.
The result goes into C0 in tools/evaluate.py.      python tools/tune_rival.py"""
import sys; from pathlib import Path; R = Path(__file__).parents[1]; sys.path[:0] = [str(R), str(R / 'tools')]
import numpy as np, warnings; warnings.filterwarnings('ignore')
from train_things import load
from rollcall import things; from rollcall.predict import cuts,weigh,fuse,decide,brain,K,KNOWN,RENAMED; from rollcall.species import INFO
cuts()['rival']=1.; E,M=load(); P={}; [P.setdefault(m['photo'],[]).append(i) for i,m in enumerate(M)]; B=brain('image'); sci={INFO[c]['sci'] for c in KNOWN}; rows=[]
sel=[p for p in P if M[P[p][-1]]['role']=='known' and M[P[p][-1]]['split']=='cal']       # calibration photos of known species only
print('calibration photos',len(sel))
for p in sel:
    i=P[p]; m=M[i[-1]]; reg=[(*M[j]['box'],M[j]['md'],M[j]['weight']) for j in i[:-1]]; o=weigh(reg,E[i[:-1]] if reg else None,m['md'],[tuple(t) for t in m['things']],lambda:E[i[-1:]],wit=[M[j]['wit'] for j in i])
    if not o['found']: continue
    st,k=decide(fuse([o['outcome']],np.zeros(K))[0],0.)
    if st!='known': continue
    lead,lp,kin=things.nearest(o['emb'][int(np.argmax([r[4] for r in o['boxes']]))] if len(o['emb'])==len(o['boxes']) else o['emb'][0],B); lead=RENAMED.get(lead,lead); rows.append((m['damage'],lead not in sci,lp,KNOWN[k]==m['main'],lead,KNOWN[k]))
D=np.array([(a=='clean',b,c,d) for a,b,c,d,*_ in rows],float); print('named',len(D),'right',D[:,3].mean().round(4))
for t in (.3,.4,.45,.5,.55,.6,.65,.7,.8,.9): r=(D[:,1]==1)&(D[:,2]>t); print(t,'would lose its name: right ones',round(float(r[D[:,3]==1].mean()),4),'wrong ones',round(float(r[D[:,3]==0].mean()),3), 'clean',round(float(r[D[:,0]==1].mean()),4))
