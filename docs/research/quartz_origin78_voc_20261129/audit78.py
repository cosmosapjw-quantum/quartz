"""Independent scalar replay of locked roots/arena plus bounded fresh reference inference."""
from plan78 import D,ROOT,P77,P76,P75,T,sha,read,family
import sys,json,gzip,collections,math,statistics,subprocess
sys.path.insert(0,str(P77))
from audit77 import winner
from fit78 import rows,calibrate
from collect78 import inputs,load_eval,ref_action,proof,from_history,b
def close(x,y):return math.isclose(x,y,rel_tol=1e-11,abs_tol=1e-12)
def costs(r):
 for k in ('actual_nn','cpu_ns','wall_ns'):assert type(r[k]) is int and r[k]>=0
 c=r['cache_receipt'];assert c['physical']==r['actual_nn'] and c['logical']==c['physical']+c['hits']
def move_check(pre,r,d,chosen,cfg,which,ref,joint,base):
 assert d['program78']==which and d['genes']==cfg['genes'] and d['context_mode']==cfg['mode'] and d['price']==.5
 assert d['anchor']==base['anchor'] and d['features']==base['features'] and d['ranks']==base['ranks']
 for k,v in d['features'].items():
  xs=ref[k];rr=(sum(x<v for x in xs)+sum(x<=v for x in xs))/(2*len(xs));assert close(rr,d['ranks'][k])
 f=[x for x in cfg['genes'] if x in d['ranks']] or ['GAP']
 diff=sum(d['ranks'][x] for x in f)/len(f)
 if cfg['mode']=='ADD':
  v=(d['ranks']['JSD']+d['ranks']['SUSC'])/2;xs=joint['ADD'];diff=(sum(x<v for x in xs)+sum(x<=v for x in xs))/(2*len(xs));assert close(v,d['context_score'])
 assert close(diff,d['difficulty'])
 cap=max(4,min(16,round(cfg['target']+8*(diff-.5)))) if cfg['adaptive'] else cfg['target']
 assert 4<=cap<=16 and d['visits']==cap==r['cap'] and r['visits']<=cap
 assert r['resident76']['choice']=={k:d[k] for k in ('anchor','genes','visits')}
 assert len(r['resident76']['paths'])==r['visits']
 h=pre['history'];safe=set(pre['safe'])
 assert chosen in safe and d['anchor'] in safe and r['history']==h
 for path in r['resident76']['paths']:
  assert path and path[0] in safe and len(set(path))==len(path) and all(0<=m<49 and m not in h for m in path)
  assert all(winner(h+path[:i]) is None for i in range(len(path)))
 if cap==4:expected=d['anchor']
 else:
  expected=r['move'];edges={a:(n,w) for a,n,w,_ in r['allocation65']['edges']};bd={a:(lo,hi) for a,lo,hi in r['partial']['bounds']}
  def q(a):
   n,w=edges[a];lo,hi=bd[a];return max(lo,min(hi,w/n if n else 0))
  for g in cfg['genes']:
   if g=='VOTE':expected=r['allocation65']['fallback']
   if g=='RETAIN' and q(expected)-q(d['anchor'])<=.1:expected=d['anchor']
 assert expected==chosen
 costs(r)
def reference_check(x,h,a,bounds):
 lo,hi=bounds;assert len(x['values'])==len(x['raw'])==2
 assert all(-1-1e-12<=v<=1+1e-12 for v in x['raw'])
 assert all(close(v,max(lo,min(hi,raw))) for v,raw in zip(x['values'],x['raw']))
 assert all(type(x[k]) is int and x[k]>=0 for k in ('calls','cpu_ns','wall_ns'))
 if x['source']=='root_bound':assert lo==hi and x['values']==[lo,lo] and x['calls']==0
 elif x['source']=='terminal':
  w=winner(h+[a]);assert w is not None and x['values']==[w*(1-2*(len(h)%2))]*2 and x['calls']==0
 elif x['source']=='child_bound':
  aa,bb=from_history(h+[a]);p=1-2*((len(h)+1)%2)
  z=proof(aa,bb) if p==1 else proof(bb,aa)
  assert z['interval'][0]==z['interval'][1] and x['raw']==[-z['interval'][0]]*2 and x['calls']==0
 else:
  assert x['source']=='child_puct' and len(x['trace'])==2
  for t,k,v in zip(x['trace'],(32,96),x['raw']):
   assert t['cap']==t['visits']==k and 1<=t['n']<=k and t['nn']==1+k-t['terminal'] and close(v,-t['w']/t['n']) and t['leader'] not in h+[a]
  assert x['calls']==x['trace'][-1]['nn']
def audit_root(p,doc,ref,joint):
 total=collections.Counter();diagn={};all_cases={}
 for split in ('TRAIN','CAL','TEST'):
  lock=read(D/f'{split}_LOCK.json');assert sha(D/f'{split}_LOCK.json')==sha(T/f'{split}_LOCK.json')
  eligible=rows(split,D);seen=set();ct=collections.Counter();leader32=[];leader96=[];refdrift=[];deltas=[];dsign=collections.Counter()
  for f in lock['files']:
   assert sha(D/f['file'])==f['sha256'];part=collections.Counter()
   for line in gzip.open(D/f['file'],'rt'):
    x=json.loads(line);j=x['job'];s=x['seed'];key=(j['id'],s);assert key not in seen;seen.add(key)
    assert j in p['jobs'] and j['split']==split and s in p['seeds']
    h=list(j['opening']);assert winner(h) is None;assert len(x['screen'])<=p['scan_plies']+1
    scr=0
    for i,t in enumerate(x['screen']):
     assert t['history']==h and winner(h) is None;scr+=t['nn']+t.get('baseline_nn',0)
     if i<len(x['screen'])-1:assert t['safe']<2
     if 'baseline_move' in t:
      assert t['safe']<2 and t['baseline_move'] not in h;h.append(t['baseline_move'])
    assert h==x['history'] and scr==x['screen_nn']
    assert x['eligible']==bool(x['screen'] and x['screen'][-1]['safe']>=2)
    part['scanned']+=1;part['eligible']+=x['eligible'];part['screen_nn']+=scr
    for k in ('program_nn','reference_nn'):part[k]+=x.get(k,0)
    part['programs']+=len(x.get('arms',{}));part['reference_actions']+=len(x.get('reference',{}))
    if not x['eligible']:continue
    pre=x['prefix'];assert pre['history']==h and len(pre['safe'])>=2
    base=b.choose(pre,doc,ref,b.config([],4,False),.5)
    assert x['bin']==2*int(base['ranks']['JSD']>=.5)+int(base['ranks']['SUSC']>=.5)
    aa=x['arms'];assert set(aa)==set(p['arms']) and set(x['order'])==set(aa) and len(x['order'])==len(aa)
    bd={a:(lo,hi) for a,lo,hi in pre['bounds']};rv=x['reference'];assert set(rv)=={str(z['chosen']) for z in aa.values()}
    for a,z in rv.items():
     reference_check(z,h,int(a),bd[int(a)])
     refdrift.append(abs(z['raw'][0]-z['raw'][1]))
     if z['source']=='child_puct':leader32.append(z['trace'][0]['n']);leader96.append(z['trace'][1]['n'])
    assert sum(z['calls'] for z in rv.values())==x['reference_nn']
    v0=rv[str(aa['C0']['chosen'])]['values'];nn0=aa['C0']['result']['actual_nn']
    for a,z in aa.items():
     r=z['result'];d=z['decision'];move_check(pre,r,d,z['chosen'],p['arms'][a],a,ref,joint,base)
     vv=rv[str(z['chosen'])]['values'];ds=[v-b0 for v,b0 in zip(vv,v0)]
     assert close(z['gain'],min(ds)) and z['extra']==max(0,r['actual_nn']-nn0)
     if z['chosen']!=aa['C0']['chosen']:
      deltas.append(abs(ds[0]-ds[1]));dsign[str(tuple(0 if abs(d)<1e-12 else (1 if d>0 else -1) for d in ds))]+=1
    assert sum(z['result']['actual_nn'] for z in aa.values())==x['program_nn']
    for a,bb in [('C0','U8'),('U8','U12'),('U12','U16')]:
     a0=aa[a]['result']['resident76']['paths'];b0=aa[bb]['result']['resident76']['paths'];assert b0[:len(a0)]==a0
   assert dict(part)==f['counts'];ct.update(part)
  assert dict(ct)==lock['counts'];total.update(ct)
  def desc(a):return dict(n=len(a),median=statistics.median(a),mean=statistics.fmean(a),max=max(a)) if a else None
  diagn[split]=dict(leader_visits32=desc(leader32),leader_visits96=desc(leader96),abs_reference_value_change=desc(refdrift),abs_contrast_change=desc(deltas),changed_signs=dict(dsign))
  all_cases[split]=eligible;print('ROOT_AUDIT',split,dict(ct),diagn[split],flush=True)
 return total,diagn,all_cases
def audit_arena(p,m,doc,ref,joint):
 lock=read(D/'ARENA_LOCK.json');assert sha(D/'ARENA_LOCK.json')==sha(T/'ARENA_LOCK.json')
 total=collections.Counter();seen=set();choices=collections.Counter()
 for ff in lock['files']:
  path=D/ff['file'];assert sha(path)==ff['sha256'];part=collections.Counter()
  for line in gzip.open(path,'rt'):
   ep=json.loads(line);assert set(ep)==set(m['arena_arms']);e=ep['C0'];key=(e['job']['id'],e['seed'],e['color']);assert key not in seen;seen.add(key)
   for name,g in ep.items():
    j=g['job'];s=g['seed'];color=g['color'];assert j in p['jobs'] and j['split']=='ARENA' and (j['id'],s,color)==key and g['arm']==name
    h=list(j['opening']);nn=0
    for r in g['rows']:
     assert winner(h) is None and r['history']==h and r['ply']==len(h)
     side=1-2*(len(h)%2);assert r['player']==side and r['arm']==('Q' if side==color else 'B')
     move=r['played'];assert type(move) is int and 0<=move<49 and move not in h;costs(r);nn+=r['actual_nn']
     if 'voc78' in r:
      assert side==color;d=r['voc78']['decision'];pre=r['resident76']['prefix'];base=b.choose(pre,doc,ref,b.config([],4,False),.5)
      a=m[name]['mapping'][2*int(base['ranks']['JSD']>=.5)+int(base['ranks']['SUSC']>=.5)] if name in ('VOC_GLOBAL','VOC_CONTEXT') else name
      assert r['voc78']['chosen']==move;move_check(pre,r,d,move,p['arms'][a],a,ref,joint,base);choices[name]+=1
     else:
      assert move==r['move']
      if side!=color:assert r['cap']==32
      else:assert r['kind'] in ('CERTIFICATE','PARTIAL47')
     h.append(move)
    w=winner(h);assert w is not None and w==g['winner'] and h==g['history'] and g['score2']==1+color*w and nn==g['actual_nn']
    part['games']+=1;part['moves']+=len(g['rows']);part['physical']+=nn
   for name in ('VOC_GLOBAL','VOC_CONTEXT'):
    if m[name]['mapping']==['C0']*4:assert ep[name]['history']==ep['C0']['history'] and ep[name]['score2']==ep['C0']['score2'] and ep[name]['actual_nn']==ep['C0']['actual_nn']
   part['episodes']+=1
  assert dict(part)==ff['counts'];total.update(part)
 assert dict(total)==lock['counts'] and seen=={(j['id'],s,c) for j in p['jobs'] if j['split']=='ARENA' for s in p['seeds'] for c in (-1,1)}
 print('ARENA_AUDIT',dict(total),'decisions',dict(choices),flush=True)
 return total,choices
def main():
 p=read(D/'PLAN78.json');m=read(D/'MODEL78.json');doc,ref,joint=inputs()
 # All artifact and checkpoint identities independently re-read.
 for f,dig in p['prior_locks'].items():assert sha(ROOT/f)==dig
 for f,dig in p['refs'].items():assert sha(ROOT/f)==dig
 for v in p['models'].values():assert sha(v['path'])==v['sha256']
 assert len({tuple(family(j['opening'])) for j in p['jobs']})==len(p['jobs'])
 for j in p['jobs']:assert list(family(j['opening']))==j['family']
 src=ROOT/'docs/research/quartz_kinetic46_confirm_20261127/k46_engine.py'
 total,diagn,xs=audit_root(p,doc,ref,joint)
 z=calibrate(xs['TRAIN'],xs['CAL'],p)
 assert all(m[k]==json.loads(json.dumps(v)) for k,v in z.items())
 # Freeze committed before TEST and ARENA, no test-dependent policy selection.
 prefix=str(D.relative_to(ROOT));frozen=subprocess.check_output(['git','show','a6d9716d:'+prefix+'/MODEL78.json'])
 assert frozen==(D/'MODEL78.json').read_bytes()
 pretest_files=subprocess.check_output(['git','ls-tree','-r','--name-only','a6d9716d',prefix],text=True).splitlines()
 assert not any('/TEST_' in x or '/ARENA_' in x for x in pretest_files)
 ac,choices=audit_arena(p,m,doc,ref,joint)
 replay=[]
 for s in p['seeds']:
  ev=load_eval(s);count=0
  for r in xs['TEST']:
   if r['seed']!=s:continue
   bd={a:(l,u) for a,l,u in r['prefix']['bounds']}
   for a,x in r['reference'].items():
    if x['source']!='child_puct':continue
    y=ref_action(ev,r['history'],int(a),*bd[int(a)],p['reference_caps'])
    for k in ('values','raw','calls','trace','source'):assert y[k]==x[k],(s,r['job']['id'],a,k)
    replay.append(dict(seed=s,job=r['job']['id'],action=int(a),calls=y['calls']));count+=1
    if count==4:break
   if count==4:break
  assert count==4
  assert ev.rows==sum(x['calls'] for x in replay if x['seed']==s)
 out=dict(root_counts=dict(total),arena_counts=dict(ac),arena_decisions=dict(choices),diagnostics=diagn,reference_replay=replay,reference_source_sha256=sha(src),fit_replay=True,pretest_lock_commit='a6d9716d9b1d399b7c9cc100e9ddb1ae46c62a35',limitations=['reference labels are finite-depth same-evaluator estimates','fresh inference replay uses same independent Python reference algorithm, not a minimax oracle','native proof receipts are not exhaustively re-proved','timing from parallel workers is descriptive'])
 (D/'AUDIT78.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 print('AUDIT PASS',dict(total),dict(ac),'arena choices',sum(choices.values()),'reference replays',len(replay),flush=True)
if __name__=='__main__':main()
