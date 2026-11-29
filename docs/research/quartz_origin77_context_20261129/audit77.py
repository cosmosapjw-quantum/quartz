"""Audit actual trace integrity and independently reconstruct legal 7x7 four-in-row board outcomes.
Cost totals include both physical NN evaluations and observed CPU/wall time.
"""
from pathlib import Path
import json,gzip,hashlib,collections,math,sys
D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def winner(h):
 b=[0]*49
 for i,m in enumerate(h):
  assert type(m)==int and 0<=m<49 and b[m]==0
  b[m]=1-2*(i%2)
 for r in range(7):
  for c in range(7):
   s=b[7*r+c]
   if not s:continue
   for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
    if 0<=r+3*dr<7 and 0<=c+3*dc<7 and all(b[7*(r+k*dr)+c+k*dc]==s for k in range(1,4)):
     return s
 return 0 if len(h)==49 else None
def cap_score(mode,x,y):
 return {'ADD':(x+y)/2,'AND':x*y,'OR':x+y-x*y,'XOR':x+y-2*x*y}[mode]
def verify(loc):
 plan=read(D/'PLAN77.json');lock=read(loc/'DEV_LOCK.json');arch=read(D/'ARCHIVE77.json');ref=read(D.parent/'quartz_origin76_evolve_20261129'/'REFERENCE.json')['features']
 assert lock['plan']==sha(D/'PLAN77.json') and lock['policy']==sha(D/'policy77.py') and lock['runner']==sha(D/'games77.py') and lock['binary']==plan['binary_sha256']
 jobs={j['id']:j for j in plan['jobs']};arms=plan['arms'];seen=set();total=collections.Counter();data=[];kind=collections.Counter();kinds=collections.Counter()
 for f in lock['files']:
  p=loc/f['file'];assert sha(p)==f['sha256'];cnt=collections.Counter()
  with gzip.open(p,'rt') as fh:
   for line in fh:
    ep=json.loads(line);assert set(ep)==set(arms)
    keys={(g['seed'],g['job']['id'],g['color']) for g in ep.values()};assert len(keys)==1
    key=keys.pop();assert key not in seen;seen.add(key);seed,jid,color=key;assert seed in plan['seeds'] and color in (-1,1)
    j=jobs[jid];cnt['episodes']+=1
    for name,g in ep.items():
     assert g['arm']==name and g['config']==arms[name] and g['job']==j
     h=list(j['opening']);assert winner(h) is None;lam=.5
     row=dict(arm=name,seed=seed,family=jid,geometry=j['geometry'],color=color,score2=g['score2'],games=1,q_moves=0,b_moves=0,q_cpu=0,q_wall=0,b_cpu=0,b_wall=0,q_nn=0,b_nn=0,q_budget=0,q_cap_sum=0,q_cert=0,q_partial=0)
     for r in g['rows']:
      assert winner(h) is None and r['history']==h and r['ply']==len(h)
      s=1-2*(len(h)%2);assert r['player']==s and r['arm']==('Q' if s==color else 'B')
      m=r['played'];assert type(m)==int and 0<=m<49 and m not in h
      a=r['arm'].lower();row[a+'_moves']+=1;kind[r['arm'],r['kind']]+=1
      for k in ('cpu_ns','wall_ns','actual_nn'):assert type(r[k])==int and r[k]>=0
      assert r['actual_nn']==r['physical_nn']==r['cache_receipt']['physical']
      row[a+'_cpu']+=r['cpu_ns'];row[a+'_wall']+=r['wall_ns'];row[a+'_nn']+=r['actual_nn']
      if a=='b':assert r['cap']==32 and 'budget77' not in r and r['played']==r['move']
      elif 'budget77' in r:
       d=r['budget77']['decision'];p=r['resident76']['prefix'];cfg=arms[name];assert d['genes']==cfg['genes'] and d['context_mode']==cfg['mode'] and d['price']==lam
       assert m==r['budget77']['chosen'] and m in p['safe'] and d['anchor'] in p['safe']
       assert r['resident76']['choice']=={k:d[k] for k in ('anchor','genes','visits')}
       for k,v in d['features'].items():
        rr=ref[k];v0=(sum(t<v for t in rr)+sum(t<=v for t in rr))/(2*len(rr));assert abs(d['ranks'][k]-v0)<1e-12
       ks=[x for x in cfg['genes'] if x in ref] or ['GAP']
       diff=sum(d['ranks'][k] for k in ks)/len(ks)
       if cfg['mode']!='ORIGINAL':
        v=cap_score(cfg['mode'],d['ranks']['JSD'],d['ranks']['SUSC']);assert abs(v-d['context_score'])<1e-12
        rr=arch['rank_reference'][cfg['mode']];diff=(sum(t<v for t in rr)+sum(t<=v for t in rr))/(2*len(rr))
       assert abs(diff-d['difficulty'])<1e-12
       cap=max(4,min(16,round(8+8*(diff-lam)))) if cfg['adaptive'] else 8
       assert 4<=cap==d['visits']==r['cap']<=16 and r['visits']<=cap
       assert m==(d['anchor'] if cap==4 else r['move'])
       next_lam=max(0.,min(1.,lam+.2*(r['visits']-8)/8)) if cfg['adaptive'] and 'DUAL' in cfg['genes'] else lam
       assert abs(next_lam-r['budget77']['next_price'])<1e-12;lam=next_lam
       row['q_budget']+=1;row['q_cap_sum']+=cap;kinds[name,'budget']+=1
      else:
       assert r['kind'] in ('CERTIFICATE','PARTIAL47') and m==r['move']
       row['q_cert' if r['kind']=='CERTIFICATE' else 'q_partial']+=1
      h.append(m)
     w=winner(h);assert w is not None and w==g['winner'] and h==g['history'] and g['score2']==1+color*w
     assert row['q_nn']+row['b_nn']==g['actual_nn'];cnt['games']+=1;cnt['moves']+=len(g['rows']);cnt['physical']+=g['actual_nn'];data.append(row)
  assert dict(cnt)==f['counts'];total.update(cnt)
 assert dict(total)==lock['counts'] and seen=={(s,j,c) for s in plan['seeds'] for j in jobs for c in (1,-1)}
 out=dict(counts=dict(total),trace_sha256={f['file']:f['sha256'] for f in lock['files']},kind={'/'.join(k):v for k,v in sorted(kind.items())},independent_board_reconstruction=True,scalar_rank_cap_price_replay=True,unique_matched_episodes=len(seen),raw_lock=sha(loc/'DEV_LOCK.json'),rows=data)
 return out
if __name__=='__main__':
 out=verify(Path(sys.argv[1]));(D/'AUDIT77.json').write_text(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=2,sort_keys=True)+'\n');(D/'GAMES77.json').write_text(json.dumps(out['rows'],indent=2,sort_keys=True)+'\n')
 print('AUDIT PASS',out['counts'],out['kind'],'scalar decisions',sum(r['q_budget'] for r in out['rows']))
