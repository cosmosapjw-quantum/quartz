"""Locked-data audit; independent scalar joint posterior readout and fresh trajectory replay."""
from paths83 import D,ROOT,T,read,sha,family
from data83 import rows,raw,labels,historical,unique
from fit83 import fit_all
from collect83 import inputs,b,load_eval,continuation,native58
from bridge83 import HistoryResident
from policy82 import context,evidence,prefix_move,PREFIX
from action83 import snapshot,pool,feature
from policy83 import context_vector
from audit80 import screen_check,check_cont,boardkey,winner,move_check,costs
import collections as C,json,subprocess,itertools,math
def receipt(r,h):
 costs(r);rec=r['cache_receipt'];seen=set();hits=[];leaf=0
 aa=sum(1<<m for m in h[::2]);bb=sum(1<<m for m in h[1::2]);root=aa|bb
 for i,(a,d,p,recent) in enumerate(rec['keys']):
  assert a&d==0 and a&aa==aa and d&bb==bb
  n=(a|d).bit_count()-len(h);assert n>=0 and p==1-2*((len(h)+n)%2)
  assert len(recent)==min(7,n) and len(set(recent))==len(recent)
  for j,m in enumerate(recent):
   assert 0<=m<49 and not (root>>m&1) and ((a if p*(-1)**(len(recent)-j)==1 else d)>>m)&1
  k=(a,d,p,tuple(recent))
  if k in seen:hits.append(i)
  else:leaf+=n>0;seen.add(k)
 assert hits==rec['hit_indices'] and len(seen)==r['actual_nn']==rec['physical'] and rec['logical']==len(rec['keys'])
 return leaf
def root(r,p,doc,ref,joint):
 h=r['history'];pre=r['prefix'];aa=r['arms'];cont=r['continuations']
 assert pre['history']==h and len(pre['safe'])>=2 and winner(h) is None
 base=b.choose(pre,doc,ref,b.config([],4,False),.5);a0=aa['C0']['chosen']
 assert a0==base['anchor'] and r['bin']==context(pre,base)
 assert set(aa)==set(p['arms'])==set(r['order']) and len(r['order'])==len(aa)
 assert set(map(int,cont))=={z['chosen'] for z in aa.values()}|set(pool(pre,a0))|set(pool(snapshot(pre,aa['U8']['result']),a0))
 for a,q in cont.items():
  assert set(q)==set(p['continuation']) and int(a) in pre['safe']
  for mode,z in q.items():check_cont(z,h,int(a),mode)
 v0=[cont[str(a0)][k]['payoff'] for k in p['continuation']];nn0=aa['C0']['result']['actual_nn'];leaf=0
 for a,z in aa.items():
  d=z['decision'];x=z['result'];m=z['chosen'];leaf+=receipt(x,h)
  if a in PREFIX:
   move_check(pre,x,d,d['anchor'],p['arms'][a],a,ref,joint,base)
   assert m==prefix_move(pre,d['anchor'],a) and x['actual_nn']==nn0
  else:move_check(pre,x,d,m,p['arms'][a],a,ref,joint,base)
  ds=[cont[str(m)][k]['payoff']-v for k,v in zip(p['continuation'],v0)]
  assert z['delta']==ds and z['changed']==(m!=a0) and z['extra']==max(0,x['actual_nn']-nn0)
  assert evidence(x,d,m)==z['evidence'] and (z['evidence']==0)==(m==a0)
 assert sum(z['result']['actual_nn'] for z in aa.values())==r['program_nn']
 assert sum(z['nn'] for q in cont.values() for z in q.values())==r['continuation_nn']
 for a,b0 in [('C0','U8'),('U8','U12'),('U12','U16')]:
  x=aa[a]['result']['resident76']['paths'];y=aa[b0]['result']['resident76']['paths'];assert y[:len(x)]==x
 for f,g in itertools.product((0,1),repeat=2):
  x,y=(aa[f'F{f}{g}{t}']['result'] for t in (0,1))
  assert x['resident76']['paths']==y['resident76']['paths'] and x['actual_nn']==y['actual_nn'] and x['allocation65']['edges']==y['allocation65']['edges']
 return leaf
def root_audit(p,doc,ref,joint):
 total=C.Counter();xs={};keys={};exactkeys={};programleaf=0
 for sp in ('TRAIN','CAL','TEST'):
  l=read(D/f'{sp}_LOCK.json');assert sha(D/f'{sp}_LOCK.json')==sha(T/f'{sp}_LOCK.json')
  ct=C.Counter();seen=set()
  for f in l['files']:
   assert sha(D/f['file'])==f['sha256'];part=C.Counter();pl=0
   for x in raw(D/f['file']):
    j=x['job'];s=x['seed'];assert j in p['jobs'] and j['split']==sp and s in p['seeds'] and (j['id'],s) not in seen;seen.add((j['id'],s))
    screen_check(x,p);part['screened']+=1;part['eligible']+=len(x['roots']);part['screen_nn']+=x['screen_nn']
    for r in x['roots']:
     assert r['job']==j and r['seed']==s;pl+=root(r,p,doc,ref,joint)
     part['programs']+=len(r['arms']);part['program_nn']+=r['program_nn'];part['continuation_nn']+=r['continuation_nn'];part['actions']+=len(r['continuations']);part['continuations']+=sum(len(q) for q in r['continuations'].values());part['continuation_moves']+=sum(len(z['rows']) for q in r['continuations'].values() for z in q.values())
   part['feature_rows']=part['screen_nn']+part['program_nn']+part['continuation_nn'];part['leaf_rows']=f['counts']['leaf_rows']
   assert pl<=part['leaf_rows']<=pl+part['screen_nn']+part['continuation_nn']
   assert dict(part)==f['counts'];ct.update(part);programleaf+=pl
  assert dict(ct)==l['counts'] and seen=={(j['id'],s) for j in p['jobs'] if j['split']==sp for s in p['seeds']}
  total.update(ct);xs[sp]=rows(sp,D);keys[sp]={boardkey(r['history']) for r in xs[sp]}
  exactkeys[sp]={(r['seed'],tuple(sorted(r['history'][::2])),tuple(sorted(r['history'][1::2]))) for r in xs[sp]}
  print('ROOT_AUDIT',sp,dict(ct),'canonical boards',len(keys[sp]),'program leaf',programleaf,flush=True)
 overlaps={f'{a}/{b}':len(keys[a]&keys[b]) for a,b in [('TRAIN','CAL'),('TRAIN','TEST'),('CAL','TEST')]}
 exact={f'{a}/{b}':len(exactkeys[a]&exactkeys[b]) for a,b in [('TRAIN','CAL'),('TRAIN','TEST'),('CAL','TEST')]}
 assert not any(exact.values()),exact
 return dict(total),xs,overlaps,exact,programleaf
def scalar_score(model,pre,base,a,seed,stage,spec,price):
 if a==base['anchor']:return 0.
 fs=feature(pre,base,a,seed,stage);x=[v for g in spec['groups'] for v in fs[g]]
 mu=[sum(t*M[k] for t,M in zip(x,model['M']))*model['scale'][k] for k in (0,1)]
 q=max(0.,sum(x[i]*model['P'][i][j]*x[j] for i in range(len(x)) for j in range(len(x))))
 v=[model['scale'][0],-price*model['scale'][1]]
 var=max(0.,q*sum(v[i]*model['Sigma'][i][j]*v[j] for i in (0,1) for j in (0,1)))
 if spec['gate']=='SAFE' and mu[0]<0:return -1e9
 return mu[0]-price*mu[1]-(math.sqrt(var) if spec['gate'] in ('LCB','SAFE') else 0.)
def arena_audit(p,m,doc,ref,joint):
 l=read(D/'ARENA_LOCK.json');assert sha(D/'ARENA_LOCK.json')==sha(T/'ARENA_LOCK.json')
 for k,f in [('model','MODEL83.json'),('plan','PLAN83.json'),('runner','arena83.py'),('collect','collect83.py'),('policy','policy83.py'),('bridge','bridge83.py')]:assert l[k]==sha(D/f)
 ct=C.Counter();seen=set();ch=C.Counter();accepts=C.Counter();buys=C.Counter()
 for f in l['files']:
  assert sha(D/f['file'])==f['sha256'];part=C.Counter()
  for ep in raw(D/f['file']):
   assert set(ep)==set(m['arena_arms']);e=ep['C0'];key=(e['job']['id'],e['seed'],e['color']);assert key not in seen;seen.add(key)
   for name,g in ep.items():
    j=g['job'];s=g['seed'];color=g['color'];assert j in p['jobs'] and j['split']=='ARENA' and (j['id'],s,color)==key and g['arm']==name
    h=j['opening'].copy();nn=0
    for r in g['rows']:
     assert winner(h) is None and r['history']==h and r['ply']==len(h);side=1-2*(len(h)%2);assert r['player']==side and r['arm']==('Q' if side==color else 'B')
     move=r['played'];assert type(move) is int and 0<=move<49 and move not in h
     part['leaf_rows']+=receipt(r,h);nn+=r['actual_nn']
     if 'voc83' in r:
      assert side==color;v=r['voc83'];d=dict(v['decision']);pre=r['resident76']['prefix'];base=b.choose(pre,doc,ref,b.config([],4,False),.5)
      a=m['aliases'].get(name,name);g0=m['grammars'].get(a);which=d['program83'];d['program78']=which
      if g0 is not None:
       spec=g0['spec'];model=g0['model'];paid=spec['buy']=='PAID' or (spec['buy']=='ADAPT' and sum(u*t for u,t in zip(context_vector(pre,base,s),model['acquire']))>0.)
       assert d['grammar83']==a and d['paid83']==paid and which==('U8' if paid else 'C0')
       move_check(pre,r,d,b.readout(r,d),p['arms'][which],which,ref,joint,base)
       snap=snapshot(pre,r if paid else None)
       sc={str(k):scalar_score(model,snap,base,k,s,int(paid),spec,m['price']) for k in pool(snap,base['anchor'],spec['pool'])}
       assert set(sc)==set(v['scores']) and all(math.isclose(t,v['scores'][k],rel_tol=1e-9,abs_tol=1e-10) for k,t in sc.items())
       expected=min(map(int,sc),key=lambda k:(-round(sc[str(k)],12),k!=base['anchor'],k))
       assert move==expected
      else:
       assert d['grammar83'] is None and which==a and d['paid83']==(d['visits']>4)
       if a in PREFIX:
        move_check(pre,r,d,d['anchor'],p['arms'][a],a,ref,joint,base);assert move==prefix_move(pre,d['anchor'],a)
       else:move_check(pre,r,d,move,p['arms'][a],a,ref,joint,base)
       assert v['scores'] is None
      assert v['chosen']==move and v['changed']==(move!=d['anchor']) and v['physical_extra']==r['actual_nn']-pre['physical']>=0
      ch[name]+=1;accepts[name]+=int(v['changed']);buys[name]+=int(v['physical_extra']>0)
     else:
      assert move==r['move']
      if side!=color:assert r['cap']==32
      else:assert r['kind'] in ('CERTIFICATE','PARTIAL47')
     h.append(move)
    w=winner(h);assert w is not None and w==g['winner'] and h==g['history'] and g['score2']==1+color*w and nn==g['actual_nn']
    part['games']+=1;part['moves']+=len(g['rows']);part['physical']+=nn
   for a,x in m['aliases'].items():
    for v,y in m['aliases'].items():
     if x==y:assert all(ep[a][k]==ep[v][k] for k in ('history','score2','actual_nn'))
   part['episodes']+=1
  part['feature_rows']=part['physical'];assert dict(part)==f['counts'];ct.update(part)
 assert dict(ct)==l['counts'] and seen=={(j['id'],s,c) for j in p['jobs'] if j['split']=='ARENA' for s in p['seeds'] for c in (-1,1)}
 print('ARENA_AUDIT',dict(ct),'decisions',dict(ch),'changes',dict(accepts),'buys',dict(buys),flush=True)
 return dict(ct),dict(ch),dict(accepts),dict(buys)
def replay(p,xs,doc,ref,joint):
 rr=[];native58.T=T
 for seed in p['seeds']:
  ev=load_eval(seed);r=next(x for x in xs['TEST'] if x['seed']==seed and len(x['continuations'])>1);a0=r['arms']['C0']['chosen'];a1=next(int(a) for a in sorted(r['continuations']) if int(a)!=a0)
  with HistoryResident(ev,bin=T/'mcts_demo') as s:
   for a in (a0,a1):
    for mode in p['continuation']:
     z=continuation(s,ev,r['history'],a,p,p['arms'],doc,ref,joint,mode);old=r['continuations'][str(a)][mode]
     for k in ('mode','forced','actor','history','winner','payoff','nn'):assert z[k]==old[k]
     def strip(x):return [{k:v for k,v in t.items() if k not in ('cpu_ns','wall_ns')} for t in x['rows']]
     assert strip(z)==strip(old);rr.append(dict(seed=seed,job=r['job']['id'],action=a,mode=mode,nn=z['nn']))
  assert ev.rows==sum(x['nn'] for x in rr if x['seed']==seed)
 print('CONTINUATION_REPLAY',len(rr),'NN',sum(x['nn'] for x in rr),flush=True);return rr
def main():
 p=read(D/'PLAN83.json');m=read(D/'MODEL83.json');doc,ref,joint=inputs()
 for f,d in {**p['prior_locks'],**p['refs']}.items():assert sha(ROOT/f)==d
 for v in p['models'].values():assert sha(v['path'])==v['sha256']
 fam={tuple(family(j['opening'])) for j in p['jobs']};assert len(fam)==len(p['jobs']);old=set()
 for file in p['prior_locks']:
  for x in read(ROOT/file).get('jobs',[]):
   if isinstance(x,dict) and isinstance(x.get('opening'),list) and len(x['opening'])==4 and all(type(a)==int and 0<=a<49 for a in x['opening']):old.add(tuple(family(x['opening'])))
 assert not(fam&old)
 counts,xs,overlaps,exact,pl=root_audit(p,doc,ref,joint)
 z=fit_all(labels('TRAIN',D),labels('CAL',D),historical(),p,read(D/'GA83.json'));assert all(m[k]==json.loads(json.dumps(v)) for k,v in z.items())
 commit='26595547dab733c40861ddb0d1bda846da95f814';prefix=str(D.relative_to(ROOT))
 assert subprocess.check_output(['git','show',commit+':'+prefix+'/MODEL83.json'])==(D/'MODEL83.json').read_bytes()
 fs=subprocess.check_output(['git','ls-tree','-r','--name-only',commit,prefix],text=True).splitlines();assert not any('/TEST_' in x or '/ARENA_' in x for x in fs)
 a,c,ac,bu=arena_audit(p,m,doc,ref,joint);rr=replay(p,xs,doc,ref,joint)
 out=dict(root_counts=counts,program_leaf_receipts=pl,arena_counts=a,arena_decisions=c,arena_changes=ac,arena_buys=bu,canonical_cross_split_overlap=overlaps,exact_cross_split_overlap=exact,fit_replay=True,pretest_lock_commit=commit,continuation_replay=rr)
 (D/'AUDIT83.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('AUDIT83_PASS',json.dumps({k:v for k,v in out.items() if k!='continuation_replay'}),flush=True)
if __name__=='__main__':main()
