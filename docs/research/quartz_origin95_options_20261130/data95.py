from paths95 import *
import gzip,collections as C
STAGES=(0,1,2,4)
def lines(p):
 with gzip.open(p,'rt') as f:yield from map(json.loads,f)
def write_lines(p,rows):
 assert not p.exists()
 with gzip.open(p,'wt',compresslevel=4) as f:
  for r in rows:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
def locked(p,split):
 l=read(p/f'{split}_LOCK.json')
 for z in l['files']:
  f=p/z['file'];assert sha(f)==z['sha256'];yield from lines(f)
def compact(s):
 return {k:s[k] for k in ('k','physical','safe','edges','geometry','bounds','history','incumbent')}
def safe_prior(s):return max((e for e in s['edges'] if e[0] in s['safe']),key=lambda e:(e[3],-e[0]))[0]
def label(c):return [c['payoff'],c['own_nn']]
def historical():
 seen={}
 for split in ('RETAINED','HIST','TRAIN','TEST'):
  for ep in locked(P92,split):
   for r in ep['roots']:
    h=r['history'];s=r['stages'];rr={str(k):r['readouts'][str(k)]['a'] for k in STAGES};a=safe_prior(s['0'])
    assert all(rr[str(k)] in s[str(k)]['safe'] and s[str(k)]['physical']==r['readouts'][str(k)]['nn'] for k in STAGES)
    pool=set(rr.values())|{a};labels={str(x):label(r['cont'][str(x)]['GEOM']) for x in pool if str(x) in r['cont']}
    for x in labels:
     z=r['cont'][x]['GEOM'];assert z['forced']==int(x) and z['mode']=='GEOM' and z['color']==r['color']
    x=dict(family=r['family'],seed=r['seed'],color=r['color'],history=h,stages={str(k):compact(s[str(k)]) for k in STAGES},readouts=rr,prior=a,labels=labels,source=split)
    key=(x['seed'],tuple(h),x['color'])
    if key in seen:assert seen[key]['labels']==labels
    else:seen[key]=x
 return list(seen.values())
def main():
 rows=historical();assert len(rows)==read(D/'INTAKE.json')['unique']
 write_lines(RUN/'HISTORICAL.jsonl.gz',rows)
 miss=[dict(index=i,seed=r['seed'],color=r['color'],history=r['history'],move=r['prior'],family=r['family']) for i,r in enumerate(rows) if str(r['prior']) not in r['labels']]
 dump(RUN/'MISSING.json',miss)
 p=read(D/'PLAN95.json');p94=read(P94/'RAPFI_PLAN94.json')
 rap=[];ct=C.Counter()
 for s in ('RAPFI_TRAIN','RAPFI_CAL'):
  for e in locked(P94,s):
   ct['exposures']+=1;z=e['pair']
   if z is None:ct['no_pair']+=1;continue
   assert z['delta'][1]==z['root_delta']+z['future_delta'] and z['root_delta']>=0
   if z['same']:assert z['delta'][0]==0 and z['future_delta']==0
   rap.append(dict(family=e['job']['family'],features=z['features'],delta=z['delta'],root_delta=z['root_delta'],future_delta=z['future_delta'],same=z['same'],source=s))
 dump(RUN/'RAPFI_DEV.json',rap)
 dump(D/'DATA_LOCK.json',dict(historical=sha(RUN/'HISTORICAL.jsonl.gz'),missing=sha(RUN/'MISSING.json'),rapfi=sha(RUN/'RAPFI_DEV.json'),roots=len(rows),missing_prior=len(miss),rapfi_pairs=len(rap),rapfi_exposure=dict(ct),source=sha(Path(__file__)),rapfi_locks={s:sha(P94/f'{s}_LOCK.json') for s in ('RAPFI_TRAIN','RAPFI_CAL')}))
 print(read(D/'DATA_LOCK.json'))
if __name__=='__main__':main()
