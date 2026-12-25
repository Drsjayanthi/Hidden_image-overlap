"""Later within-class search: high-pass correlation at every shift with at least 1% shared area. Needs the images and an NVIDIA GPU (about 5 minutes). Run from the repository folder."""
import sys,time,numpy as np,pandas as pd,torch
sys.path.insert(0,'code')
from config import *
from a2_overlap import hp
t=time.time(); fs=files(); N=len(fs); cls=np.array([p.parent.name for p in fs]); H=np.stack([hp(p) for p in fs]).astype('f4')
H-=H.mean((1,2),keepdims=True); H/=H.std((1,2),keepdims=True)+1e-6
T=torch.from_numpy(H).cuda(); n=512; F=lambda x:torch.fft.rfft2(x,s=(n,n)); O=F(torch.ones(1,256,256).cuda()); G=lambda z:torch.fft.irfft2(z,s=(n,n))
n0=G(O.conj()*O).round()[0]; ok=n0>=655
out=[]
for c in np.unique(cls):
    I=np.where(cls==c)[0]; X=T[I]; f=F(X); f2=F(X*X)
    # correlation z(s)=sum a(x) b(x+s): conj(A)*B
    nn=n0.clamp(min=1)
    ma=torch.cat([G(f[k:k+25].conj()*O) for k in range(0,100,25)]); va=torch.cat([G(f2[k:k+25].conj()*O) for k in range(0,100,25)])/nn-(ma/nn)**2
    mb=torch.cat([G(O.conj()*f[k:k+25]) for k in range(0,100,25)]); vb=torch.cat([G(O.conj()*f2[k:k+25]) for k in range(0,100,25)])/nn-(mb/nn)**2
    for u in range(99):
        for v0 in range(u+1,100,50):
            v=slice(v0,min(100,v0+50)); r=(G(f[u].conj()[None]*f[v])/nn-ma[u]*mb[v]/nn**2)/torch.sqrt((va[u]*vb[v]).clamp(min=1e-4))
            r=torch.where(ok&(va[u]>.02)&(vb[v]>.02),r,torch.tensor(-1.).cuda()); m,ix=r.flatten(1).max(1)
            for q,(a,b) in enumerate(zip(m.tolist(),ix.tolist())):
                if a>=.85: dy,dx=b//n,b%n; out.append((I[u],I[v0+q],dx-n if dx>256 else dx,dy-n if dy>256 else dy,a,n0.flatten()[b].item()/65536))
R=pd.DataFrame(out,columns='i j dx dy r area'.split()); A=pd.read_csv(AUDIT/'tierA_shared_ground_pairs.csv'); K=set(zip(A.i,A.j)); J=set(map(tuple,pd.read_csv('code/visual_rejects.csv')[['i','j']].values))
R['known']=[(a,b) in K for a,b in zip(R.i,R.j)]; R['rej']=[(a,b) in J for a,b in zip(R.i,R.j)]; R['fi']=[fs[k].stem for k in R.i]; R['fj']=[fs[k].stem for k in R.j]
g=pd.read_csv(MANIF/'groups.csv'); R['sameB']=g.groupB.values[R.i]==g.groupB.values[R.j]
R.to_csv('verification/v7_missed_overlap_candidates.csv',index=False); print(round(time.time()-t),'s'); w=A[A.cls_i==A.cls_j]
print('known within',len(w),'refound r>=.9',(R.known&(R.r>=.9)).sum()); X=R[~R.known&(R.r>=.9)]; print('new >=.9',len(X),X.fi.str.rstrip('0123456789').value_counts().to_dict())
print(X[~X.fi.str.startswith('agri')].sort_values('r',ascending=False).to_string())
