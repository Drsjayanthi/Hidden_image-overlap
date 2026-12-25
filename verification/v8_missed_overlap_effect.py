"""Main result without the tests that the later-found overlap candidates could affect. Uses the saved predictions only. Run from the repository folder."""
import sys,json,numpy as np,pandas as pd
sys.path.insert(0,'code'); from config import *
R=pd.read_csv('verification/v7_missed_overlap_candidates.csv'); X=R[~R.known&(R.r>=.9)&~R.fi.str.startswith('agri')&~(R.fi.str.startswith('runway')&(R.area<.0142))].sort_values('r',ascending=False).reset_index(drop=True)
real=[0,2,3,4,5,*range(7,19),20,21,23,24,25,*range(27,33),35,36,37,40,42,43]; V=X.loc[real]
g=pd.read_csv(MANIF/'groups.csv'); A=pd.read_csv(AUDIT/'tierA_shared_ground_pairs.csv'); old=set(A.i)|set(A.j); new=(set(V.i)|set(V.j))-old
print('clear new pairs',len(V),'images not counted before',len(new),'-> pairs',160+len(V),'images',len(old|new),(len(old|new)/2100)); print('area median/max',V.area.median(),V.area.max(),'<=5%',(V.area<=.05).sum())
nb={}
for a,b in zip(X.i,X.j): nb.setdefault(a,set()).add(b); nb.setdefault(b,set()).add(a)   # all 55 candidates: cautious
P=json.load(open('manifests/conference_plan.json')); rng=np.random.default_rng(7)
def mg(z): L=z['logits'].astype(float);k=np.arange(len(L));y=z['y'].astype(int);s=L[k,y].copy();L[k,y]=-np.inf;return s-L.max(1)
flip=lambda d:((np.abs(rng.choice([-1.,1.],(100000,len(d)))@d)/len(d)>=abs(d.mean())-1e-12).sum()+1)/100001
for m in ('resnet50','vit_b16','mobilenetv3','swin_t'):
    r=[]
    for p in P:
        M=[mg(np.load(f'runs/main/{m}_{p["id"]}_a{a}.npz')) for a in (0,1)]; seen=set(p['train'])|{u[k] for u in p['units'] for k in ('donor','filler')}
        for i,u in enumerate(p['units']+p['sham']): e=u['exposed_arm']; r.append(('sham' if i>=len(p['units']) else 'overlap',u.get('cluster',u['target']),M[e][i]-M[1-e][i],bool(nb.get(u['target'],set())&seen)))
    D=pd.DataFrame(r,columns='k c d hit'.split())
    for k,q in D.groupby('k'):
        for n,z in (('all',q),('affected dropped',q[~q.c.isin(q.c[q.hit])])): d=z.groupby('c').d.mean().values; print(f'{m:12}{k:8}{n:17} n={len(d):4} mean={d.mean():+.4f} p={flip(d):.5f}')
hit=[(u['cluster'],bool(set(p["train"])&nb.get(u["target"],set())),bool(({v[k] for v in p['units'] for k in ('donor','filler')})&nb.get(u['target'],set()))) for p in P for u in p['units'] if nb.get(u['target'],set())]
print('clusters hit via shared training set',len({h[0] for h in hit if h[1]}),'| via added slot',len({h[0] for h in hit if h[2]}),'| tests via added slot',sum(h[2] for h in hit))
