"""Derive and replay development-only phenotype observations; no holdout read."""
import pathlib,math,json,gzip,collections,itertools,hashlib,random
D=pathlib.Path(__file__).resolve().parent;P=D.parent/'quartz_origin76_evolve_20261129'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def form(mode,x,y):
 if mode=='AND':return x*y
 if mode=='OR':return x+y-x*y
 if mode=='XOR':return x+y-2*x*y
 if mode=='ADD':return (x+y)/2
 raise ValueError(mode)
def main():
 archive=[]; obs=collections.defaultdict(dict); ranks={}; locks={}
 for i in range(3):
  pop=P/f'POP{i}.json';fit=P/f'FITNESS{i}.json'
  locks[str(pop.relative_to(P))]=sha(pop);locks[str(fit.relative_to(P))]=sha(fit)
  scores=read(fit)
  for g in read(pop):archive.append(dict(**g,fitness=scores[g['id']]))
  for p in sorted(P.glob(f'G{i}_*.jsonl.gz')):
   locks[p.name]=sha(p)
   for line in gzip.open(p,'rt'):
    for arm,g in json.loads(line).items():
     for r in g['rows']:
      if not r.get('budget76'):continue
      k=(g['seed'],tuple(r['history'])); b=r['budget76']['decision']; v=(b['visits'],r['played'])
      if k in ranks:assert ranks[k]==b['ranks']
      ranks[k]=b['ranks']
      if arm in ('U8','C0'):continue
      if arm in obs[k]:assert obs[k][arm]==v
      obs[k][arm]=v
 pairs=collections.defaultdict(lambda:[0,0,0])
 for o in obs.values():
  for a,b in itertools.combinations(sorted(o),2):
   s=pairs[a,b];s[0]+=1;s[1]+=o[a][0]!=o[b][0];s[2]+=o[a][1]!=o[b][1]
 # Deduplicate exact same observed action/cap vector only on full common coverage; no extrapolation.
 output=dict(parent='2a6c5f8ce348d1f7dd658462faeec12f436241e4',input_sha256=locks,archive=archive,common_states=len(obs),multi_states=sum(len(x)>1 for x in obs.values()),observations=sum(map(len,obs.values())),pairs=[dict(a=a,b=b,common=v[0],cap_diff=v[1],move_diff=v[2]) for (a,b),v in sorted(pairs.items())],rank_reference={m:sorted(form(m,r['JSD'],r['SUSC']) for r in ranks.values()) for m in ('AND','OR','XOR','ADD')},rank_reference_states=len(ranks))
 assert len(archive)==28 and len(pairs)==378
 for i in range(101):
  for j in range(101):
   x,y=i/100,j/100;a,b,c=(form(m,x,y) for m in ('AND','OR','XOR'))
   assert all(-1e-15<=v<=1+1e-15 for v in (a,b,c))
   assert math.isclose(a+b,x+y,abs_tol=1e-14)
 (D/'ARCHIVE77.json').write_text(json.dumps(output,sort_keys=True,indent=2)+'\n')
 print('archive',len(archive),'common',len(obs),'multi',output['multi_states'],'observations',output['observations'],'pairs',len(pairs),'rank reference',len(ranks),'grid 10201 PASS')
 print('identical on >=15 shared',sum(v[0]>=15 and v[1:]==[0,0] for v in pairs.values()))
if __name__=='__main__':main()
