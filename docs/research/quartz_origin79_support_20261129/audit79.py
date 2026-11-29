"""Raw scalar trace, exact late-board, pretest model, and separate Rapfi audits."""
from plan79 import D,ROOT,P78,P77,P76,T,read,sha,family
from fit79 import rows,calibrate,target
from collect79 import inputs,b,proof,from_history
import sys,json,gzip,collections,math,subprocess,functools,statistics
sys.path.insert(0,str(P78));from audit78 import move_check,costs
sys.path.insert(0,str(P77));from audit77 import winner
def near(a,b):return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)
def refcheck(z,h,a,bd,caps):
 lo,hi=bd;assert z['mode'] in ('PUCT','BAL') and len(z['values'])==len(caps)
 assert all(type(z[k]) is int and z[k]>=0 for k in ('calls','cpu_ns','wall_ns'))
 if z['source']!='child_search':
  if z['source']=='root_bound':assert lo==hi;v=lo
  elif z['source']=='terminal':
   w=winner(h+[a]);assert w is not None;v=w*(1-2*(len(h)%2))
  else:
   assert z['source']=='child_bound';aa,bb=from_history(h+[a]);p=1-2*((len(h)+1)%2);q=proof(aa,bb) if p==1 else proof(bb,aa)
   assert q['interval'][0]==q['interval'][1];v=-q['interval'][0]
  assert lo<=v<=hi and z['calls']==0 and z['trace']==[] and all(x==dict(leader=v,weighted=v,maximum=v) for x in z['values']);return
 assert len(z['trace'])==len(caps);old=None
 legal=[i for i in range(49) if i not in h+[a]]
 for t,c,v in zip(z['trace'],caps,z['values']):
  n,w=t['n'],t['w'];assert t['legal']==legal and len(n)==len(w)==len(legal) and t['cap']==c and sum(n)==c
  assert all(type(x)==int and x>=0 and abs(y)<=x+1e-10 for x,y in zip(n,w))
  idx=max(range(len(n)),key=lambda i:(n[i],-i))
  raw=dict(leader=-w[idx]/n[idx],weighted=-sum(w)/c,maximum=-max(y/x for x,y in zip(n,w) if x))
  assert t['leader']==legal[idx] and t['leader_n']==n[idx] and t['min_n']==min(n) and t['nn']==1+c-t['terminal']
  assert all(near(raw[k],t['raw'][k]) and near(v[k],max(lo,min(hi,raw[k]))) for k in raw)
  if z['mode']=='BAL':assert min(n)==c//len(n) and max(n)-min(n)<=1
  if old:
   assert t['terminal']>=old['terminal'] and all(x>=y for x,y in zip(n,old['n']))
   assert all(abs(x-y)<=dn-on+1e-9 for x,y,dn,on in zip(w,old['w'],n,old['n']))
  old=t
 assert z['calls']==old['nn']
def root_audit(p,doc,ref,joint):
 total=collections.Counter();eligible={}
 for split in ('TRAIN','CAL','TEST'):
  lock=read(D/f'{split}_LOCK.json');assert sha(D/f'{split}_LOCK.json')==sha(T/f'{split}_LOCK.json')
  xs=rows(split,D);eligible[split]=xs;seen=set();ct=collections.Counter()
  for f in lock['files']:
   assert sha(D/f['file'])==f['sha256'];part=collections.Counter()
   for line in gzip.open(D/f['file'],'rt'):
    x=json.loads(line);j=x['job'];s=x['seed'];key=(j['id'],s);assert key not in seen;seen.add(key)
    assert j in p['jobs'] and j['split']==split and s in p['seeds']
    h=list(j['opening']);assert winner(h) is None and len(x['screen'])<=p['scan_plies']+1
    scr=0
    for i,t in enumerate(x['screen']):
     assert t['history']==h and winner(h) is None;scr+=t['nn']+t.get('baseline_nn',0)
     if i<len(x['screen'])-1:assert t['safe']<2
     if 'baseline_move' in t:assert t['safe']<2 and t['baseline_move'] not in h;h.append(t['baseline_move'])
    assert h==x['history'] and scr==x['screen_nn'] and x['eligible']==bool(x['screen'] and x['screen'][-1]['safe']>=2)
    part['scanned']+=1;part['eligible']+=x['eligible'];part['screen_nn']+=scr
    for k in ('program_nn','reference_nn'):part[k]+=x.get(k,0)
    part['programs']+=len(x.get('arms',{}));part['reference_actions']+=len(x.get('reference',{}))
    if not x['eligible']:continue
    pre=x['prefix'];assert pre['history']==h and len(pre['safe'])>=2
    base=b.choose(pre,doc,ref,b.config([],4,False),.5);assert x['bin']==2*int(base['ranks']['JSD']>=.5)+int(base['ranks']['SUSC']>=.5)
    aa=x['arms'];assert set(aa)==set(p['arms']) and set(x['order'])==set(aa) and len(x['order'])==len(aa)
    bd={a:(lo,hi) for a,lo,hi in pre['bounds']};rv=x['reference'];assert set(rv)=={str(z['chosen']) for z in aa.values()}
    for a,q in rv.items():
     assert set(q)=={'PUCT','BAL'}
     for mode,z in q.items():assert z['mode']==mode;refcheck(z,h,int(a),bd[int(a)],p['reference_caps'])
    assert sum(z['calls'] for q in rv.values() for z in q.values())==x['reference_nn']
    b0=aa['C0']['chosen'];v0=target(rv[str(b0)],1);nn0=aa['C0']['result']['actual_nn']
    for a,z in aa.items():
     r=z['result'];d=z['decision'];move_check(pre,r,d,z['chosen'],p['arms'][a],a,ref,joint,base)
     vv=target(rv[str(z['chosen'])],1);assert near(z['gain'],min(v-u for v,u in zip(vv,v0))) and z['extra']==max(0,r['actual_nn']-nn0) and z['changed']==(z['chosen']!=b0)
    assert sum(z['result']['actual_nn'] for z in aa.values())==x['program_nn']
    for a,b1 in [('C0','U8'),('U8','U12'),('U12','U16')]:
     x0=aa[a]['result']['resident76']['paths'];y=aa[b1]['result']['resident76']['paths'];assert y[:len(x0)]==x0
   assert dict(part)==f['counts'];ct.update(part)
  assert dict(ct)==lock['counts'] and seen=={(j['id'],s) for j in p['jobs'] if j['split']==split for s in p['seeds']}
  total.update(ct);print('ROOT_AUDIT',split,dict(ct),flush=True)
 return total,eligible
def arena_audit(p,m,doc,ref,joint):
 lock=read(D/'ARENA_LOCK.json');assert sha(D/'ARENA_LOCK.json')==sha(T/'ARENA_LOCK.json')
 assert lock['model']==sha(D/'MODEL79.json') and lock['plan']==sha(D/'PLAN79.json') and lock['runner']==sha(D/'arena79.py') and lock['collect']==sha(D/'collect79.py')
 total=collections.Counter();seen=set();choices=collections.Counter()
 for f in lock['files']:
  assert sha(D/f['file'])==f['sha256'];part=collections.Counter()
  for line in gzip.open(D/f['file'],'rt'):
   ep=json.loads(line);assert set(ep)==set(m['arena_arms']);e=ep['C0'];key=(e['job']['id'],e['seed'],e['color']);assert key not in seen;seen.add(key)
   for name,g in ep.items():
    j=g['job'];s=g['seed'];color=g['color'];assert j in p['jobs'] and j['split']=='ARENA' and (j['id'],s,color)==key and g['arm']==name
    h=list(j['opening']);nn=0
    for r in g['rows']:
     assert winner(h) is None and r['history']==h and r['ply']==len(h);side=1-2*(len(h)%2)
     assert r['player']==side and r['arm']==('Q' if side==color else 'B')
     move=r['played'];assert type(move) is int and 0<=move<49 and move not in h;costs(r);nn+=r['actual_nn']
     if 'voc79' in r:
      assert side==color;d=dict(r['voc79']['decision']);d['program78']=d.pop('program79');pre=r['resident76']['prefix'];base=b.choose(pre,doc,ref,b.config([],4,False),.5)
      a=m[name]['mapping'][2*int(base['ranks']['JSD']>=.5)+int(base['ranks']['SUSC']>=.5)] if name in ('GLOBAL','DIRECT','FACTOR') else name
      assert r['voc79']['chosen']==move;move_check(pre,r,d,move,p['arms'][a],a,ref,joint,base);choices[name]+=1
     else:
      assert move==r['move']
      if side!=color:assert r['cap']==32
      else:assert r['kind'] in ('CERTIFICATE','PARTIAL47')
     h.append(move)
    w=winner(h);assert w is not None and w==g['winner'] and h==g['history'] and g['score2']==1+color*w and nn==g['actual_nn']
    part['games']+=1;part['moves']+=len(g['rows']);part['physical']+=nn
   for name in ('GLOBAL','DIRECT','FACTOR'):
    if m[name]['mapping']==['C0']*4:assert ep[name]['history']==ep['C0']['history'] and ep[name]['score2']==ep['C0']['score2'] and ep[name]['actual_nn']==ep['C0']['actual_nn']
   part['episodes']+=1
  assert dict(part)==f['counts'];total.update(part)
 assert dict(total)==lock['counts'] and seen=={(j['id'],s,c) for j in p['jobs'] if j['split']=='ARENA' for s in p['seeds'] for c in (-1,1)}
 print('ARENA_AUDIT',dict(total),'decisions',dict(choices),flush=True)
 return total,choices
def late_audit(p):
 q=read(D/'LATE79.json');assert q['plan']==sha(D/'PLAN79.json') and q['source']==sha(D/'late79.py')
 def win_at(b,m):
  r,c=divmod(m,7);v=b[m]
  for dr,dc in ((0,1),(1,0),(1,1),(1,-1)):
   n=1
   for s in (-1,1):
    i,j=r+s*dr,c+s*dc
    while 0<=i<7 and 0<=j<7 and b[7*i+j]==v:n+=1;i+=s*dr;j+=s*dc
   if n>=4:return True
  return False
 @functools.lru_cache(None)
 def solve(board,side):
  if 0 not in board:return 0
  best=-1
  for a,x in enumerate(board):
   if x:continue
   b=board[:a]+(side,)+board[a+1:]
   v=1 if win_at(b,a) else -solve(b,-side);best=max(best,v)
   if best==1:break
  return best
 seen={};ct=collections.Counter()
 for r in q['rows']:
  h=r['job']['late'];assert len(h)==41 and winner(h) is None;board=[0]*49
  for i,a in enumerate(h):board[a]=1-2*(i%2)
  board=tuple(board);side=1-2*(len(h)%2);truth={}
  if r['job']['id'] not in seen:
   solve.cache_clear()
   for a,x in enumerate(board):
    if x:continue
    z=board[:a]+(side,)+board[a+1:];truth[str(a)]=1 if win_at(z,a) else -solve(z,-side)
   seen[r['job']['id']]=truth
  assert r['truth']==seen[r['job']['id']]
  best=max(r['truth'].values());assert r['truth'][str(r['C0']['move'])]==best and r['truth'][str(r['B32']['move'])]==best
  for a,rr in r['reference'].items():
   for z in rr.values():refcheck(z,h,int(a),(-1,1),p['reference_caps']);assert all(all(v==r['truth'][a] for v in d.values()) for d in z['values'])
  ct['cases']+=1;ct['labels']+=len(r['truth'])
 assert len(seen)==8 and ct['cases']==24 and ct['labels']==192
 print('LATE_AUDIT',dict(ct),'independent tuple negamax boards',len(seen),flush=True)
 return dict(ct,unique_boards=len(seen))
def deep_audit(p,xs):
 d=read(D/'DEEP79.json');assert d['plan']==sha(D/'PLAN79.json') and d['source']==sha(D/'depth79.py')
 ct=collections.Counter()
 for r in d['rows']:
  rr=next(x for x in xs[r['split']] if x['seed']==r['seed'] and x['job']==r['job']);assert rr['history']==r['history'] and rr['arms']['C0']['chosen']==r['base']
  bd={a:(l,u) for a,l,u in rr['prefix']['bounds']}
  for a,v in r['refs'].items():
   for mode,z in v.items():
    refcheck(z,r['history'],int(a),bd[int(a)],[96,384,1536]);old=rr['reference'][a][mode];assert z['trace'][:2]==old['trace'] and z['values'][:2]==old['values'];ct['nn']+=z['calls']
  a=r['refs'][str(r['alternative'])];b=r['refs'][str(r['base'])]
  assert r['contrasts']==[[x-y for x,y in zip(target(a,i),target(b,i))] for i in range(3)];ct['pairs']+=1
 assert ct['pairs']==d['counts']['matched_pairs'] and ct['nn']==d['counts']['physical_nn']
 print('DEEP_AUDIT',dict(ct),flush=True)
 return dict(ct)
def main():
 p=read(D/'PLAN79.json');m=read(D/'MODEL79.json');doc,ref,joint=inputs()
 for f,d in {**p['prior_locks'],**p['refs']}.items():assert sha(ROOT/f)==d
 for v in p['models'].values():assert sha(v['path'])==v['sha256']
 fam={tuple(family(j['opening'])) for j in p['jobs']};assert len(fam)==len(p['jobs'])
 old=set()
 for file in p['prior_locks']:
  for x in read(ROOT/file).get('jobs',[]):
   if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening']):old.add(tuple(family(x['opening'])))
 assert not (fam&old)
 total,xs=root_audit(p,doc,ref,joint);z=calibrate(xs['TRAIN'],xs['CAL'],p);assert all(m[k]==json.loads(json.dumps(v)) for k,v in z.items())
 prefix=str(D.relative_to(ROOT));assert subprocess.check_output(['git','show','bf5c1a99:'+prefix+'/MODEL79.json'])==(D/'MODEL79.json').read_bytes()
 fs=subprocess.check_output(['git','ls-tree','-r','--name-only','bf5c1a99',prefix],text=True).splitlines();assert not any('/TEST_' in x or '/ARENA_' in x for x in fs)
 ac,ch=arena_audit(p,m,doc,ref,joint);la=late_audit(p);da=deep_audit(p,xs)
 result=dict(root_counts=dict(total),arena_counts=dict(ac),arena_decisions=dict(ch),late=la,deep=da,fit_replay=True,pretest_lock_commit='bf5c1a9983213148e85792fcef843df476fb44a6')
 (D/'AUDIT79.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print('AUDIT_PASS',result,flush=True)
if __name__=='__main__':main()
