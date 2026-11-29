"""Discrete typed tactical channels. No minimax bounds used as empirical outcome labels."""
from plan75 import P
import sys,math,numpy as np
sys.path.insert(0,str(P));import robust74 as old
ent=old.old;ATOMS=old.ATOMS;U=old.U
GROUP=np.array([(int(np.sign(a))+1)*3+int(np.sign(b))+1 for a,b in ATOMS]);POLICIES=('C0','LEAF','LEAF2','FRONT','CUT','HARD','ADAPT','FRONT0')
def ms(pre):return [pre['incumbent'],*dict(pre['targets']).values()]
def rich(pre):
 g=dict(pre['geometry']);return any(g[m][0] or g[m][2] or g[m][3] or g[m][5] or g[m][1]>=2 or g[m][4]>=2 for m in ms(pre))
def category(r):
 op=r['resident75']['op'];t=r['typed75'];i=(op-1)%3;before=t['before'][i][1:];after=t['after'][i][1:]
 if op<=6:
  q=r['allocation65']['steps'][-1]
  if q[2]:assert q[1] in (-1,0,1);return int(q[1])+1
  return 3 if before!=after else 4
 if after[0]==after[1]:return after[0]+1
 if before!=after:return 3
 rr=t['frontier']['replies'];n=sum(x[1]==x[2] for x in rr)
 return 4 if 2*n>=len(rr) else 5 if n else 6
def summary(p,L,b):
 p=np.asarray(p);L=np.asarray(L);q=p@L;post=(p[:,None]*L/q).T;mu=p@U;after=post@U
 e=float(q@(after.max(1)-after[:,b]));dx=after-mu;cov=(dx.T*q)@dx;pi=ent.soft(mu/.1);H=(np.diag(pi)-np.outer(pi,pi))/.1
 m=float(np.max(abs(q@after-mu)));assert m<1e-12 and e>=-1e-12
 return dict(evsi=max(0.,e),q=q.tolist(),mean=mu.tolist(),after=after.tolist(),martingale=m,mi=float(np.sum(p[:,None]*L*np.log(L/q))),fish=float(np.trace(H@cov)/2),smooth=float(q@(.1*np.logaddexp.reduce(after/.1,axis=1))-.1*np.logaddexp.reduce(mu/.1)),cov=cov.tolist())
def table(doc,op,g):return doc['channels'][str(op)][str(int(g))]
def decide(pre,doc,pol):
 z=ent.decide(pre,doc['O73'],'C0');z['policy']=pol
 if pol=='C0' or z['fallback']:return z
 moves=ms(pre);b=moves.index(z['chosen']);g=rich(pre);p=z['prior'];z['rich']=g
 if pol=='ADAPT':ops=list(range(1,10))
 elif pol=='FRONT0':
  i=max((i for i in range(3) if i!=b),key=lambda i:(z['mean'][i],i==0,-moves[i]));ops=[7+i]
 else:ops=[(1 if pol=='LEAF' else 4 if pol=='LEAF2' else 7)+b]
 for op in ops:
  a=table(doc,op,g);s=summary(p,np.asarray(a['L'])[GROUP],b);z['beliefs'][str(op)]=s;z['net'][str(op)]=s['evsi']-a['cost']
 z['op']=max([0,*ops],key=lambda o:(z['net'].get(str(o),0.),-o)) if pol=='ADAPT' else ops[0]
 return z
def readout(pre,z,r,doc):
 op=z['op'];pol=z['policy']
 if not op:return z['chosen'],None
 moves=ms(pre);p=np.array(z['prior']);b=moves.index(z['chosen']);k=category(r);a=table(doc,op,z['rich']);L=np.asarray(a['L'])[GROUP];q=p*L[:,k];q=q/q.sum()
 u=q@U;i=max(range(3),key=lambda i:(u[i],i==0,-moves[i]))
 if pol=='CUT':q=p;u=p@U;i=b
 elif pol=='HARD':
  bd=r['typed75']['after'];v=[j for j in range(3) if bd[j][1]>bd[b][2]]
  i=max(v,key=lambda j:(bd[j][1],z['mean'][j],-moves[j])) if v else b
 return moves[i],dict(category=k,posterior=q.tolist(),mean=u.tolist(),minimax=r['typed75']['after'],target=moves[(op-1)%3])
