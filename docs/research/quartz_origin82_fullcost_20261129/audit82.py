"""Locked NN evidence audit: independent scalar/path/outcome replay and fresh continuation spot-check."""
from paths82 import D,ROOT,P80,P78,T,read,sha,family
from data82 import rows,raw,labels,historical
from fit82 import calibrate,NAMES
from collect82 import inputs,b,Resident,load_eval,continuation,native58
from policy82 import context,evidence,accept,prefix_move,PREFIX
from arena82 import variant
from audit80 import screen_check,check_cont,boardkey,winner,move_check,costs
import collections as C,json,subprocess,itertools
def root(r,p,doc,ref,joint):
 h=r['history'];pre=r['prefix'];aa=r['arms'];cont=r['continuations']
 assert pre['history']==h and len(pre['safe'])>=2 and winner(h) is None
 base=b.choose(pre,doc,ref,b.config([],4,False),.5)
 assert r['bin']==context(pre,base)==2*int(base['ranks']['JSD']>=.5)+int(base['ranks']['SUSC']>=.5)
 assert set(aa)==set(p['arms'])==set(r['order']) and len(r['order'])==len(aa)
 assert set(cont)=={str(z['chosen']) for z in aa.values()}
 for a,q in cont.items():
  assert set(q)==set(p['continuation']) and int(a) in pre['safe']
  for mode,z in q.items():check_cont(z,h,int(a),mode)
 a0=aa['C0']['chosen'];v0=[cont[str(a0)][k]['payoff'] for k in p['continuation']];nn0=aa['C0']['result']['actual_nn']
 for a,z in aa.items():
  d=z['decision'];x=z['result'];m=z['chosen']
  if a in PREFIX:
   move_check(pre,x,d,d['anchor'],p['arms'][a],a,ref,joint,base)
   assert m==prefix_move(pre,d['anchor'],a) and x['actual_nn']==nn0
  else:move_check(pre,x,d,m,p['arms'][a],a,ref,joint,base)
  ds=[cont[str(m)][k]['payoff']-v for k,v in zip(p['continuation'],v0)]
  assert z['delta']==ds and z['changed']==(m!=a0) and z['extra']==max(0,x['actual_nn']-nn0)
  y=evidence(x,d,m);assert y==z['evidence'] and (y==0)==(m==a0)
 assert sum(z['result']['actual_nn'] for z in aa.values())==r['program_nn']
 assert sum(z['nn'] for q in cont.values() for z in q.values())==r['continuation_nn']
 for a,b0 in [('C0','U8'),('U8','U12'),('U12','U16')]:
  x=aa[a]['result']['resident76']['paths'];y=aa[b0]['result']['resident76']['paths'];assert y[:len(x)]==x
 for f,g in itertools.product((0,1),repeat=2):
  x,y=(aa[f'F{f}{g}{t}']['result'] for t in (0,1))
  assert x['resident76']['paths']==y['resident76']['paths'] and x['actual_nn']==y['actual_nn'] and x['allocation65']['edges']==y['allocation65']['edges']
def root_audit(p,doc,ref,joint):
 total=C.Counter();xs={};keys={}
 for sp in ('TRAIN','CAL','TEST'):
  l=read(D/f'{sp}_LOCK.json');assert sha(D/f'{sp}_LOCK.json')==sha(T/f'{sp}_LOCK.json')
  ct=C.Counter();seen=set()
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];part=C.Counter()
   for x in raw(D/f['file']):
    j=x['job'];s=x['seed'];assert j in p['jobs'] and j['split']==sp and s in p['seeds'] and (j['id'],s) not in seen;seen.add((j['id'],s))
    screen_check(x,p);part['screened']+=1;part['eligible']+=len(x['roots']);part['screen_nn']+=x['screen_nn']
    for r in x['roots']:
     assert r['job']==j and r['seed']==s;root(r,p,doc,ref,joint)
     part['programs']+=len(r['arms']);part['program_nn']+=r['program_nn'];part['continuation_nn']+=r['continuation_nn'];part['actions']+=len(r['continuations']);part['continuations']+=sum(len(q) for q in r['continuations'].values());part['continuation_moves']+=sum(len(z['rows']) for q in r['continuations'].values() for z in q.values())
   assert dict(part)==f['counts'];ct.update(part)
  assert dict(ct)==l['counts'] and seen=={(j['id'],s) for j in p['jobs'] if j['split']==sp for s in p['seeds']}
  total.update(ct);xs[sp]=rows(sp,D);keys[sp]={boardkey(r['history']) for r in xs[sp]}
  print('ROOT_AUDIT',sp,dict(ct),'semantic boards',len(keys[sp]),flush=True)
 overlaps={f'{a}/{b}':len(keys[a]&keys[b]) for a,b in [('TRAIN','CAL'),('TRAIN','TEST'),('CAL','TEST')]}
 assert not any(overlaps.values()),overlaps
 return dict(total),xs,overlaps
def arena_audit(p,m,doc,ref,joint):
 l=read(D/'ARENA_LOCK.json');assert sha(D/'ARENA_LOCK.json')==sha(T/'ARENA_LOCK.json')
 for k,f in [('model','MODEL82.json'),('plan','PLAN82.json'),('runner','arena82.py'),('collect','collect82.py'),('policy','policy82.py')]:assert l[k]==sha(D/f)
 ct=C.Counter();seen=set();ch=C.Counter();accepts=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];part=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)==set(m['arena_arms']);e=ep['C0'];key=(e['job']['id'],e['seed'],e['color']);assert key not in seen;seen.add(key)
   for name,g in ep.items():
    j=g['job'];s=g['seed'];color=g['color'];assert j in p['jobs'] and j['split']=='ARENA' and (j['id'],s,color)==key and g['arm']==name
    h=j['opening'].copy();nn=0
    for r in g['rows']:
     assert winner(h) is None and r['history']==h and r['ply']==len(h);side=1-2*(len(h)%2);assert r['player']==side and r['arm']==('Q' if side==color else 'B')
     move=r['played'];assert type(move) is int and 0<=move<49 and move not in h;costs(r);nn+=r['actual_nn']
     if 'voc82' in r:
      assert side==color;v=r['voc82'];d=dict(v['decision']);pre=r['resident76']['prefix'];base=b.choose(pre,doc,ref,b.config([],4,False),.5);bi=context(pre,base);a,k=variant(name,m,bi)
      assert (d['program82'],d['bin82'],d['gate82'])==(a,bi,k)
      d['program78']=d.pop('program82')
      if a in PREFIX:
       move_check(pre,r,d,d['anchor'],p['arms'][a],a,ref,joint,base);assert v['proposed']==prefix_move(pre,d['anchor'],a)
      else:move_check(pre,r,d,v['proposed'],p['arms'][a],a,ref,joint,base)
      y=evidence(r,d,v['proposed']);use=(y!=0) if k=='FIXED' else accept(m[k],bi,a,y)
      assert y==v['evidence'] and use==v['accepted'] and move==v['chosen']==(v['proposed'] if use else d['anchor'])
      ch[name]+=1;accepts[name]+=int(use)
     else:
      assert move==r['move']
      if side!=color:assert r['cap']==32
      else:assert r['kind'] in ('CERTIFICATE','PARTIAL47')
     h.append(move)
    w=winner(h);assert w is not None and w==g['winner'] and h==g['history'] and g['score2']==1+color*w and nn==g['actual_nn']
    part['games']+=1;part['moves']+=len(g['rows']);part['physical']+=nn
   for a in NAMES:
    if m[a]['mapping']==['C0']*4:assert ep[a]['history']==ep['C0']['history'] and ep[a]['actual_nn']==ep['C0']['actual_nn']
   part['episodes']+=1
  assert dict(part)==f['counts'];ct.update(part)
 assert dict(ct)==l['counts'] and seen=={(j['id'],s,c) for j in p['jobs'] if j['split']=='ARENA' for s in p['seeds'] for c in (-1,1)}
 print('ARENA_AUDIT',dict(ct),'decisions',dict(ch),'accept',dict(accepts),flush=True);return dict(ct),dict(ch),dict(accepts)
def replay(p,xs,doc,ref,joint):
 rr=[];native58.T=T
 for seed in p['seeds']:
  ev=load_eval(seed);r=next(x for x in xs['TEST'] if x['seed']==seed and len(x['continuations'])>1);a0=r['arms']['C0']['chosen'];a1=next(int(a) for a in sorted(r['continuations']) if int(a)!=a0)
  with Resident(ev,bin=T/'mcts_demo') as s:
   for a in (a0,a1):
    for mode in p['continuation']:
     z=continuation(s,ev,r['history'],a,p,p['arms'],doc,ref,joint,mode);old=r['continuations'][str(a)][mode]
     for k in ('mode','forced','actor','history','winner','payoff','nn'):assert z[k]==old[k]
     def strip(x):return [{k:v for k,v in t.items() if k not in ('cpu_ns','wall_ns')} for t in x['rows']]
     assert strip(z)==strip(old);rr.append(dict(seed=seed,job=r['job']['id'],action=a,mode=mode,nn=z['nn']))
  assert ev.rows==sum(x['nn'] for x in rr if x['seed']==seed)
 print('CONTINUATION_REPLAY',len(rr),'NN',sum(x['nn'] for x in rr),flush=True);return rr
def main():
 p=read(D/'PLAN82.json');m=read(D/'MODEL82.json');doc,ref,joint=inputs()
 for f,d in {**p['prior_locks'],**p['refs']}.items():assert sha(ROOT/f)==d
 for v in p['models'].values():assert sha(v['path'])==v['sha256']
 fam={tuple(family(j['opening'])) for j in p['jobs']};assert len(fam)==len(p['jobs']);old=set()
 for file in p['prior_locks']:
  for x in read(ROOT/file).get('jobs',[]):
   if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening']):old.add(tuple(family(x['opening'])))
 assert not(fam&old)
 counts,xs,overlaps=root_audit(p,doc,ref,joint)
 z=calibrate(historical(),labels('TRAIN',D),labels('CAL',D),p);assert all(m[k]==json.loads(json.dumps(v)) for k,v in z.items())
 commit='acd4dec2';prefix=str(D.relative_to(ROOT))
 assert subprocess.check_output(['git','show',commit+':'+prefix+'/MODEL82.json'])==(D/'MODEL82.json').read_bytes()
 fs=subprocess.check_output(['git','ls-tree','-r','--name-only',commit,prefix],text=True).splitlines();assert not any('/TEST_' in x or '/ARENA_' in x for x in fs)
 a,c,ac=arena_audit(p,m,doc,ref,joint);rr=replay(p,xs,doc,ref,joint)
 out=dict(root_counts=counts,arena_counts=a,arena_decisions=c,arena_accepts=ac,semantic_cross_split_overlap=overlaps,fit_replay=True,pretest_lock_commit=commit,continuation_replay=rr)
 (D/'AUDIT82.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('AUDIT82_PASS',json.dumps({k:v for k,v in out.items() if k!='continuation_replay'}),flush=True)
if __name__=='__main__':main()
