from paths100 import *
import gzip,collections as C,statistics as S,math
GRID=[0.,.25,.5,1.]
def cases():
 out=[];l=read(P99/'DEV99_LOCK.json');rr=ROOT.parent/'quartz_origin99_resident_run_20261130'
 for f in l['files']:
  p=rr/f['file'];assert sha(p)==f['sha256']
  with gzip.open(p,'rt') as src:
   for r in map(json.loads,src):
    z=r['arms']['1']['receipt']['resident99'];assert z['mode']==1
    out.append(dict(family=r['job']['family'],kind=r['kind'],prob=r['prob'],cell=z['cell'],
      old=z['old'],new=z['new'],bounds=z['bounds'],extra=z['extra'],
      advantage=r['labels']['dy']-.002*r['labels']['df'],dy=r['labels']['dy'],df=r['labels']['df']))
 assert len(out)==121
 exposures=read(rr/'RAP_LABELS99.json')['exposures'];fresh=C.Counter(r['family'] for r in out if r['kind']=='fresh')
 for r in out:r['weight']=1/(exposures[r['family']]*r['prob']) if r['kind']=='old' else 1/fresh[r['family']]
 return out
def result(r,d):
 clip=lambda x,i:max(r['bounds'][i][0],min(r['bounds'][i][1],x))
 lo=[clip((d*w-2)/(d*n+2),i) for i,(n,w) in enumerate(r['old'])]
 hi=[clip((d*w+2)/(d*n+2),i) for i,(n,w) in enumerate(r['old'])]
 skip=lo[0]-hi[1]>1e-10
 vals=[clip((d*w+nw-w)/(d*n+2),i) for i,((n,w),(nn,nw)) in enumerate(zip(r['old'],r['new']))]
 choose=not skip and vals[1]>vals[0]
 extra=0 if skip else r['extra']
 return dict(u=r['advantage']*choose-.002*extra,dy=r['dy']*choose,dc=r['df']*choose+extra,choose=choose,skip=skip)
def fit(rows):
 cells=[];mask=0;ds=[]
 for cell in range(4):
  rs=[r for r in rows if r['cell']==cell];mass=sum(r['weight'] for r in rs)
  # Zero-advantage pseudo-family shrinks working posterior toward STOP.
  scores=[sum(r['weight']*result(r,d)['u'] for r in rs)/(1+mass) for d in GRID]
  i=max(range(4),key=lambda j:(scores[j],GRID[j]))
  buy=scores[i]>0 and len({r['family'] for r in rs})>=3
  ds.append(GRID[i]);mask|=(1<<cell) if buy else 0
  cells.append(dict(cell=cell,scores=scores,weight=mass,families=len({r['family'] for r in rs}),buy=buy))
 return dict(delta=1.,guard=True,audit=False,mask=mask,cell_deltas=ds,cells=cells)
def main():
 rows=cases();fams=sorted({r['family'] for r in rows});oof={};counts={}
 for label in ['STOP']+[str(d) for d in GRID]+['LEARN']:
  oof[label]={};counts[label]=C.Counter()
 for fold in range(4):
  held=set(fams[fold::4]);m=fit([r for r in rows if r['family'] not in held])
  for fam in held:
   rr=[r for r in rows if r['family']==fam]
   for label in oof:
    zs=[]
    for r in rr:
     if label=='STOP' or (label=='LEARN' and not(m['mask']&(1<<r['cell']))):z=dict(u=0.,dy=0.,dc=0.,choose=False,skip=False)
     else:z=result(r,m['cell_deltas'][r['cell']] if label=='LEARN' else float(label))
     zs.append(r['weight']*z['u']);counts[label].update(switched=int(z['choose']),skipped=int(z['skip']))
    oof[label][fam]=sum(zs)
 model=fit(rows)
 write(D/'DISCOUNT_FIT100.json',dict(rows=len(rows),families=len(fams),grid=GRID,model=model,
  oof=oof,means={k:S.mean(v.values()) for k,v in oof.items()},counts={k:dict(v) for k,v in counts.items()},
  source=sha(Path(__file__)),input=sha(P99/'DEV99_LOCK.json'),
  scope='retrospective family held-out discounted readouts using actual resident99 sufficient stats and frozen Q64 continuations; not fresh arena credit; old propensity weights and fresh-first-state family means retained'))
 print('DISCOUNT100',len(rows),len(fams),model,'OOF',[(k,S.mean(v.values())) for k,v in oof.items()])
if __name__=='__main__':main()
