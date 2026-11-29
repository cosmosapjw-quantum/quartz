"""Independent board/outcome and scalar program audit; fresh bounded trajectory replay."""
from plan80 import D,ROOT,P78,P77,P76,T,read,sha,family
from data80 import rows,raw,readlock
from fit80 import calibrate,all_arms
from collect80 import inputs,b,Resident,load_eval,continuation,native58
from policy80 import cell,payoff_contrast
import sys,json,collections,math,subprocess
sys.path.insert(0,str(P78));from audit78 import move_check,costs
sys.path.insert(0,str(P77));from audit77 import winner
def nonnegative(x,*keys):assert all(type(x[k]) is int and x[k]>=0 for k in keys)
def boardkey(h):
 # full-board symmetry canonicalization, not just opening family; both colors and side preserved
 black=h[::2];white=h[1::2]
 def tr(m,rot,flip):
  r,c=divmod(m,7)
  if flip:c=6-c
  for _ in range(rot):r,c=c,6-r
  return 7*r+c
 return min((tuple(sorted(tr(m,k,f) for m in black)),tuple(sorted(tr(m,k,f) for m in white))) for k in range(4) for f in (False,True))
def check_cont(z,h,a,mode):
 actor=1-2*(len(h)%2);assert z['mode']==mode and z['forced']==a and z['actor']==actor and winner(h) is None and a not in h
 hh=h+[a]
 for r in z['rows']:
  assert winner(hh) is None
  side=1-2*(len(hh)%2);assert r['player']==side and r['role']==('Q' if side==actor else 'B')
  m=r['move'];assert type(m) is int and 0<=m<49 and m not in hh;nonnegative(r,'nn','cpu_ns','wall_ns')
  if 'cap' in r:
   assert r['role']=='Q' and r['program']==mode and r['cap']==(4 if mode=='C0' else 8)
   assert m==(r['anchor'] if mode=='C0' else r['native_move'])
  elif r['role']=='Q':assert r['kind'] in ('CERTIFICATE','PARTIAL47')
  hh.append(m)
 w=winner(hh);assert w is not None and z['winner']==w and z['history']==hh and z['payoff']==actor*w
 for key,k in [('nn','nn'),('cpu_ns','cpu_ns'),('wall_ns','wall_ns')]:assert z[key]==sum(r[k] for r in z['rows'])
def root_check(r,p,arms,doc,ref,joint):
 h=r['history'];pre=r['prefix'];aa=r['arms'];assert pre['history']==h and len(pre['safe'])>=2 and winner(h) is None
 base=b.choose(pre,doc,ref,b.config([],4,False),.5)
 assert r['bin']==cell(pre,base['ranks'],'INFO') and r['tact']==cell(pre,base['ranks'],'TACT')
 assert set(aa)==set(arms);cont=r['continuations'];assert set(cont)=={str(z['chosen']) for z in aa.values()}
 b0=aa['C0']['chosen'];v0=[cont[str(b0)][mode]['payoff'] for mode in p['continuation']];nn0=aa['C0']['result']['actual_nn']
 for a,q in cont.items():
  assert set(q)==set(p['continuation']) and int(a) in pre['safe']
  for mode,z in q.items():check_cont(z,h,int(a),mode)
 for a,z in aa.items():
  move_check(pre,z['result'],z['decision'],z['chosen'],arms[a],a,ref,joint,base)
  v=[cont[str(z['chosen'])][mode]['payoff'] for mode in p['continuation']];ds,g=payoff_contrast(v,v0)
  assert z['delta']==ds and z['gain']==g and z['changed']==(z['chosen']!=b0) and z['extra']==max(0,z['result']['actual_nn']-nn0)
 assert sum(z['result']['actual_nn'] for z in aa.values())==r['program_nn']
 assert sum(z['nn'] for q in cont.values() for z in q.values())==r['continuation_nn']
 for a,d in [('C0','U8'),('U8','U12'),('U12','U16')]:
  x=aa[a]['result']['resident76']['paths'];y=aa[d]['result']['resident76']['paths'];assert y[:len(x)]==x
def screen_check(x,p):
 j=x['job'];h=j['start'].copy();assert h[:4]==j['opening'] and len(h)==(8 if j['phase']=='quiet8' else 4)
 assert all(winner(h[:i]) is None for i in range(1,len(h)+1));ph=set();sel=[];nn=0
 for r in x['screen']:
  assert r['history']==h and winner(h) is None and len(h)<=p['scan_max_ply']
  phase='early' if len(h)<p['late_cut'] else 'late';assert phase==r['phase']
  expect=r['safe']>=2 and phase not in ph;assert r['selected']==expect
  if expect:ph.add(phase);sel.append(h.copy())
  nonnegative(r,'nn');nn+=r['nn']
  if 'baseline_move' in r:
   assert 'late' not in ph and len(h)<p['scan_max_ply'];m=r['baseline_move'];assert type(m) is int and 0<=m<49 and m not in h
   nonnegative(r,'baseline_nn');nn+=r['baseline_nn'];h.append(m)
  else:assert 'late' in ph or len(h)==p['scan_max_ply']
 assert x['screen_nn']==nn and [r['history'] for r in x['roots']]==sel
 assert 'late' in ph or len(h)>=p['scan_max_ply'] or winner(h) is not None
def root_audit(p,arms,doc,ref,joint):
 total=collections.Counter();xs={};keys={}
 for sp in ('TRAIN','CAL','TEST'):
  l=readlock(sp,D);assert sha(D/f'{sp}_LOCK.json')==sha(T/f'{sp}_LOCK.json')
  ct=collections.Counter();seen=set()
  for f in l['files']:
   part=collections.Counter()
   for x in raw(D/f['file']):
    j=x['job'];seed=x['seed'];assert j in p['jobs'] and j['split']==sp and seed in p['seeds'] and (j['id'],seed) not in seen;seen.add((j['id'],seed))
    screen_check(x,p);part['screened']+=1;part['eligible']+=len(x['roots']);part['screen_nn']+=x['screen_nn']
    for r in x['roots']:
     assert r['job']==j and r['seed']==seed and set(r['order'])==set(r['arms']) and len(r['order'])==len(r['arms'])
     part['programs']+=len(r['arms']);part['program_nn']+=r['program_nn'];part['continuation_nn']+=r['continuation_nn'];part['actions']+=len(r['continuations']);part['continuations']+=sum(len(q) for q in r['continuations'].values());part['continuation_moves']+=sum(len(z['rows']) for q in r['continuations'].values() for z in q.values())
     root_check(r,p,p['arms'] if sp=='TRAIN' else arms,doc,ref,joint)
   assert dict(part)==f['counts'];ct.update(part)
  assert dict(ct)==l['counts'] and seen=={(j['id'],s) for j in p['jobs'] if j['split']==sp for s in p['seeds']}
  total.update(ct);xs[sp]=rows(sp,D);keys[sp]={boardkey(r['history']) for r in xs[sp]}
  print('ROOT_AUDIT',sp,dict(ct),'semantic boards',len(keys[sp]),flush=True)
 # Child evidence is additive, not a repeated measurement of parent continuation.
 l=readlock('CHILD',D);old=readlock('TRAIN',D);oldfs={f['file']:f['sha256'] for f in old['files']};ct=collections.Counter();newnames=set(arms)-set(p['arms'])
 by={(r['job']['id'],r['seed'],tuple(r['history'])):r for r in rows('TRAIN',D,children=False)}
 seen=set()
 for f in l['files']:
  assert oldfs[f['source']]==f['source_sha'];part=collections.Counter()
  for x in raw(D/f['file']):
   key=(x['job_id'],x['seed'],tuple(x['history']));assert key in by and key not in seen;seen.add(key)
   r=by[key];assert set(x['arms'])==newnames and not set(x['new_continuations'])&set(r['continuations'])
   assert set(x['new_continuations'])=={str(z['chosen']) for z in x['arms'].values()}-set(r['continuations'])
   assert x['program_nn']==sum(z['result']['actual_nn'] for z in x['arms'].values()) and x['continuation_nn']==sum(z['nn'] for q in x['new_continuations'].values() for z in q.values())
   part['roots']+=1;part['programs']+=len(x['arms']);part['program_nn']+=x['program_nn'];part['continuation_nn']+=x['continuation_nn'];part['new_actions']+=len(x['new_continuations']);part['new_continuations']+=sum(len(q) for q in x['new_continuations'].values());part['continuation_moves']+=sum(len(z['rows']) for q in x['new_continuations'].values() for z in q.values())
  assert dict(part)==f['counts'];ct.update(part)
 assert seen==set(by) and dict(ct)==l['counts']
 for r in xs['TRAIN']:root_check(r,p,arms,doc,ref,joint)
 overlaps={f'{a}/{b}':len(keys[a]&keys[b]) for a,b in [('TRAIN','CAL'),('TRAIN','TEST'),('CAL','TEST')]}
 print('CHILD_AUDIT',dict(ct),'cross-split semantic overlap',overlaps,flush=True)
 return dict(total),dict(ct),xs,overlaps
def arena_audit(p,m,arms,doc,ref,joint):
 l=read(D/'ARENA_LOCK.json');assert sha(D/'ARENA_LOCK.json')==sha(T/'ARENA_LOCK.json')
 for k,f in [('model','MODEL80.json'),('plan','PLAN80.json'),('runner','arena80.py'),('collect','collect80.py'),('policy','policy80.py')]:assert l[k]==sha(D/f)
 ct=collections.Counter();seen=set();ch=collections.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];part=collections.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)==set(m['arena_arms']);e=ep['C0'];key=(e['job']['id'],e['seed'],e['color']);assert key not in seen;seen.add(key)
   for name,g in ep.items():
    j=g['job'];s=g['seed'];color=g['color'];assert j in p['jobs'] and j['split']=='ARENA' and (j['id'],s,color)==key and g['arm']==name
    h=j['opening'].copy();nn=0
    for r in g['rows']:
     assert winner(h) is None and r['history']==h and r['ply']==len(h);side=1-2*(len(h)%2)
     assert r['player']==side and r['arm']==('Q' if side==color else 'B');move=r['played'];assert type(move) is int and 0<=move<49 and move not in h
     costs(r);nn+=r['actual_nn']
     if 'voc80' in r:
      assert side==color;d=dict(r['voc80']['decision']);d['program78']=d.pop('program80');pre=r['resident76']['prefix'];base=b.choose(pre,doc,ref,b.config([],4,False),.5)
      a=m[name]['mapping'][cell(pre,base['ranks'],'TACT' if name=='TACT' else 'INFO')] if name in ('GLOBAL','DIRECT','TAIL','TACT') else name
      assert r['voc80']['chosen']==move;move_check(pre,r,d,move,arms[a],a,ref,joint,base);ch[name]+=1
     else:
      assert move==r['move']
      if side!=color:assert r['cap']==32
      else:assert r['kind'] in ('CERTIFICATE','PARTIAL47')
     h.append(move)
    w=winner(h);assert w is not None and w==g['winner'] and h==g['history'] and g['score2']==1+color*w and nn==g['actual_nn']
    part['games']+=1;part['moves']+=len(g['rows']);part['physical']+=nn
   for a in ('GLOBAL','DIRECT','TAIL','TACT'):
    if m[a]['mapping']==['C0']*4:assert ep[a]['history']==ep['C0']['history'] and ep[a]['score2']==ep['C0']['score2'] and ep[a]['actual_nn']==ep['C0']['actual_nn']
   part['episodes']+=1
  assert dict(part)==f['counts'];ct.update(part)
 assert dict(ct)==l['counts'] and seen=={(j['id'],s,c) for j in p['jobs'] if j['split']=='ARENA' for s in p['seeds'] for c in (-1,1)}
 print('ARENA_AUDIT',dict(ct),'decisions',dict(ch),flush=True)
 return dict(ct),dict(ch)
def replay(p,arms,xs,doc,ref,joint):
 rr=[];native58.T=T
 for seed in p['seeds']:
  ev=load_eval(seed);r=next(x for x in xs['TEST'] if x['seed']==seed and len(x['continuations'])>1);a0=r['arms']['C0']['chosen'];a1=next(int(a) for a in sorted(r['continuations']) if int(a)!=a0)
  with Resident(ev,bin=T/'mcts_demo') as s:
   for a in (a0,a1):
    for mode in p['continuation']:
     z=continuation(s,ev,r['history'],a,p,arms,doc,ref,joint,mode);old=r['continuations'][str(a)][mode]
     for k in ('mode','forced','actor','history','winner','payoff','nn'):assert z[k]==old[k]
     def compact(x):return [{k:v for k,v in t.items() if k not in ('cpu_ns','wall_ns')} for t in x['rows']]
     assert compact(z)==compact(old)
     rr.append(dict(seed=seed,job=r['job']['id'],action=a,mode=mode,nn=z['nn']))
  assert ev.rows==sum(x['nn'] for x in rr if x['seed']==seed)
 print('CONTINUATION_REPLAY',len(rr),'NN',sum(x['nn'] for x in rr),flush=True);return rr
def main():
 p=read(D/'PLAN80.json');m=read(D/'MODEL80.json');arms=all_arms(p);doc,ref,joint=inputs()
 for f,d in {**p['prior_locks'],**p['refs']}.items():assert sha(ROOT/f)==d
 for v in p['models'].values():assert sha(v['path'])==v['sha256']
 fam={tuple(family(j['opening'])) for j in p['jobs']};assert len(fam)==len(p['jobs']);old=set()
 for file in p['prior_locks']:
  for x in read(ROOT/file).get('jobs',[]):
   if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening']):old.add(tuple(family(x['opening'])))
 assert not(fam&old)
 counts,child,xs,overlaps=root_audit(p,arms,doc,ref,joint)
 z=calibrate(xs['TRAIN'],xs['CAL'],p,arms);assert all(m[k]==json.loads(json.dumps(v)) for k,v in z.items())
 prefix=str(D.relative_to(ROOT));commit='6e27fc38fe504b782bc34c2db397c7fab2aaa379'
 assert subprocess.check_output(['git','show',commit+':'+prefix+'/MODEL80.json'])==(D/'MODEL80.json').read_bytes()
 fs=subprocess.check_output(['git','ls-tree','-r','--name-only',commit,prefix],text=True).splitlines();assert not any('/TEST_' in x or '/ARENA_' in x for x in fs)
 a,c=arena_audit(p,m,arms,doc,ref,joint);rr=replay(p,arms,xs,doc,ref,joint)
 out=dict(root_counts=counts,child_counts=child,arena_counts=a,arena_decisions=c,semantic_cross_split_overlap=overlaps,fit_replay=True,pretest_lock_commit=commit,continuation_replay=rr)
 (D/'AUDIT80.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('AUDIT80_PASS',json.dumps({k:v for k,v in out.items() if k!='continuation_replay'}),flush=True)
if __name__=='__main__':main()
