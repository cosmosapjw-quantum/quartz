"""Family-weighted two-stage post-Q64 option learning, exact forced-Q64 labels."""
from paths98 import *
import rap98,weights98 as ww
from data95 import lines
from intake97 import rap_cont
from audit95 import replay_open,add
import collections as C,statistics,math
PRICE=.002
def intake():
 p=read(D/'PLAN98.json');l=read(D/'TARGETDEV_LOCK98.json');assert l['plan']==sha(D/'PLAN98.json') and l['audit']==sha(D/'rap98.py')
 rows=[];expo=[];ct=C.Counter()
 for f in l['files']:
  path=RUN/f['file'];assert sha(path)==f['sha256']
  if f['lane']!='RAPFI':continue
  loc=C.Counter()
  for e in lines(path):
   j=e['job'];color=e['color'];assert j==p['rapfi'][j['id']] and j['split']=='DEV'
   b,h,w=replay_open(j['opening'],15,5);xx={tuple(z['history']):z for z in e['exposures']};seen=set();screen={}
   for r in e['screen']:
    assert w is None and r['request']['history']==h==r['receipt']['history'] and r['player']==1-2*(len(h)%2)
    loc['calls']+=r['nn']
    if r['player']==color:
     loc['calls']+=r['nn'];loc['parity']+=1 # one verified no-buy replay on new binary
    if tuple(h) in xx:
     z=xx[tuple(h)];seen.add(tuple(h));assert r['player']==color and z['inc']==r['move'] and r['nn']>0
     prob=.75 if z['cell']!=0 else .25
     token=hashlib.sha256(json.dumps([202611309806,j['seed'],color,h],separators=(',',':')).encode()).digest()
     assert z['prob']==prob and z['u']==int.from_bytes(token[:8],'big')/2**64 and z['admitted']==(z['u']<prob)
     expo.append(dict(family=j['family'],cell=z['cell'],prob=prob,admitted=z['admitted']));loc['exposures']+=1
    screen[tuple(h)]=r;w=add(b,h,r['move'],15,5)
   assert h==e['history'] and seen==set(xx)
   assert {tuple(z['history']) for z in e['pairs']}=={h for h,z in xx.items() if z['admitted']}
   for z in e['pairs']:
    h=z['history'];q=z['actual'];t=q['receipt']['target98'];x=xx[tuple(h)];rap98.verify(q['receipt'],q['request']);rap98.root_equal(q,screen[tuple(h)])
    assert t['buy'] and t['incumbent']==x['inc'] and t['rival']==x['rival'] and z['prob']==x['prob'] and z['post']==t['post'] and z['cell']==x['cell']
    g0,g1=z['cont0'],z['cont1'];rap_cont(g0,h,t['incumbent'],color);rap_cont(g1,h,t['rival'],color)
    dy=g1['payoff']-g0['payoff'];df=g1['actor_nn']-g0['actor_nn'];assert (z['dy'],z['df'],z['extra'])==(dy,df,t['extra_nn'])
    loc.update(admitted=1,continuations=2,calls=q['calls']+g0['nn']+g1['nn'],switches=t['switched'],extra=t['extra_nn'])
    rows.append(dict(family=j['family'],cell=z['cell'],post=z['post'],prob=z['prob'],dy=dy,df=df,extra=z['extra']))
   loc['episodes']+=1
  for k,v in f['counts'].items():assert loc[k]==v,(f['file'],k,loc[k],v)
  ct.update(loc)
 assert dict(ct)==l['counts']['RAPFI']
 return rows,expo,dict(ct)
def groups(expo):
 return sorted({z['family'] for z in expo})
def split(expo):
 fs=groups(expo);return [set(fs[i::3]) for i in range(3)]
def wts(rows,expo):
 n=C.Counter(z['family'] for z in expo)
 return [1/(n[r['family']]*r['prob']) for r in rows]
def postfit(rows,expo):
 w=wts(rows,expo);out={}
 for k in range(8):
  z=[(r,a) for r,a in zip(rows,w) if r['post']==k];n=sum(a for r,a in z)
  mean=sum(a*(r['dy']-PRICE*r['df']) for r,a in z)/(1+n)
  fam=len({r['family'] for r,a in z})
  out[str(k)]=dict(mean=mean,families=fam,mass=n,rows=len(z),switch=fam>=3 and mean>0)
 return out
def fit(rows,expo):
 oof=[]
 for f in split(expo):
  tr=[r for r in rows if r['family'] not in f];ex=[r for r in expo if r['family'] not in f];m=postfit(tr,ex)
  for r in rows:
   if r['family'] in f:
    sw=m[str(r['post'])]['switch'];oof.append(dict(r,switch=sw,net=(r['dy']-PRICE*r['df'] if sw else 0)-PRICE*r['extra']))
 assert len(oof)==len(rows)
 pre={};n=C.Counter((r['family'],r['cell']) for r in expo)
 for k in range(4):
  f={r['family'] for r in expo if r['cell']==k};z=[r for r in oof if r['cell']==k]
  w=[1/(n[r['family'],k]*r['prob']) for r in z]
  mean=sum(a*r['net'] for r,a in zip(z,w))/(1+sum(w))
  pre[str(k)]=dict(mean=mean,families=len(f),admitted=len(z),mass=sum(w),buy=len(f)>=3 and mean>0)
 post=postfit(rows,expo)
 return dict(pre=pre,post=post,buy_mask=sum(1<<int(k) for k,v in pre.items() if v['buy']),switch_mask=sum(1<<int(k) for k,v in post.items() if v['switch']))
def cv(rows,expo):
 fz={}
 for f in split(expo):
  tr=[r for r in rows if r['family'] not in f];ex=[r for r in expo if r['family'] not in f];m=fit(tr,ex)
  for family in f:
   ee=[z for z in expo if z['family']==family];rr=[z for z in rows if z['family']==family];n=len(ee)
   v=dict(STOP=0.,ALWAYS=0.,LEARN=0.,DIRECT_ORACLE=0.)
   for r in rr:
    d=r['dy']-PRICE*r['df'];cost=PRICE*r['extra']
    v['ALWAYS']+=(d*int(r['post']%2==1)-cost)/(n*r['prob'])
    b=bool(m['buy_mask']&(1<<r['cell']));sw=bool(m['switch_mask']&(1<<r['post']))
    v['LEARN']+=int(b)*(int(sw)*d-cost)/(n*r['prob'])
    v['DIRECT_ORACLE']+=max(0.,d)/(n*r['prob'])
   fz[family]=v
 return fz
def main():
 rows,expo,ct=intake();model=fit(rows,expo);c=cv(rows,expo);means={k:statistics.mean(v[k] for v in c.values()) for k in next(iter(c.values()))}
 dump(D/'RAPFI_MODEL98.json',dict(model=model,cv=c,means=means,counts=ct,lock=sha(D/'TARGETDEV_LOCK98.json'),source=sha(Path(__file__)),scope='nested grouped development CV; inverse-propensity fixed exposure means; posterior shrinkage and min family support, not IID'))
 s=read(ww.P);eid='98:rapfi_target_oof:'+sha(D/'TARGETDEV_LOCK98.json');assert eid not in s['origin98_updates']
 old=s['rapfi_local_pair_proposal'];masses={'STOP':old['masses']['STOP64'],'ALWAYS':old['masses']['BUY96'],'LEARN':old['masses']['BUY96']}
 credits={}
 for a in masses:
  mu=means[a]-statistics.mean(means[b] for b in masses if b!=a);n=len(c);fac=math.exp(max(-1,min(1,mu*n/(n+8)/.05)));masses[a]*=fac;credits[a]=dict(mean=mu,families=n,mass=masses[a])
 z=sum(masses.values());s['rapfi_target_proposal']=dict(evidence=eid,credits=credits,probabilities={a:v/z for a,v in masses.items()},scope='new targeted computation options, prior mapping broad STOP64/BUY96; not pooled with cap extension');s['origin98_updates'].append(eid);ww.save(s)
 print('RAPFIT98',ct,'MODEL',model,'OOF',means,'WEIGHTS',s['rapfi_target_proposal'],flush=True)
if __name__=='__main__':main()
