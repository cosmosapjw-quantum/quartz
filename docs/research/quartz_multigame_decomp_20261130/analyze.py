"""Recheck receipts and independently replay every recorded trajectory, then decompose costs."""
from bridge import *
from run import OUT
from collections import Counter
import statistics
P=json.loads((OUT/'PLAN.json').read_text())
assert P['source']==sha(D/'run.py') and P['bridge']==sha(D/'bridge.py') and P['binary']==sha(BIN)
def rows(lane,mode):
 p=OUT/f'{lane}_{mode}.jsonl'; l=json.loads((OUT/f'{lane}_{mode}_LOCK.json').read_text()); a=[json.loads(s) for s in p.open()]
 assert l['plan']==sha(OUT/'PLAN.json') and l['raw']==sha(p) and l['rows']==len(a) and l['lane']==lane and l['mode']==mode
 return a
def cpu_ms(r):return sum(r[k] for k in ('python_cpu_ns','rust_cpu_ns','external_cpu_ns'))/1e6
def cost(a):return dict(calls=sum(r['calls'] for r in a),visits=sum(r['visits'] for r in a),wall_ms=sum(r['wall_ns'] for r in a)/1e6,cpu_ms=sum(map(cpu_ms,a)),inner_work=sum(r['inner_work'] for r in a),rule_requests=sum(r['rule_requests'] for r in a),n=len(a),routes=dict(Counter(r['route'] for r in a)))
def saving(a,b,key):return None if not b[key] else 100*(1-a[key]/b[key])
def delta(a,b):return {k:saving(a,b,k) for k in ('calls','visits','wall_ms','cpu_ms','inner_work','rule_requests')}
def validate(s,r,spec,full):
 cap,lock,proof,post=spec; legal=s.legal_actions();assert r['move'] in legal and r['original'] in legal
 assert 0<=r['visits']<=cap and 0<=r['calls']<=r['visits']+1
 for k in ('wall_ns','python_cpu_ns','rust_cpu_ns','external_cpu_ns','proof_ns','inner_work','rule_requests'): assert r[k]>=0,(k,r[k])
 route=r['route'];assert route in ('CAP','PRIOR','VOTE_LOCK','SOLE','WIN1','GATE47','PARTIAL47')
 if route=='SOLE':assert proof=='generic' and len(legal)==1 and r['move']==legal[0]
 if route=='WIN1':
  child=s.child(r['move']);assert proof=='generic' and child.is_terminal() and child.returns()[s.current_player()]==1
 if route in ('GATE47','PARTIAL47'):
  assert proof=='k47'
  if full:assert r['move']==(r['proof']['cold']['receipt']['gate'] if route=='GATE47' else r['proof']['cert'])
 if route in ('SOLE','WIN1','GATE47','PARTIAL47'):assert r['visits']==r['calls']==0
 else:
  assert r['calls']>=1
  if route=='CAP':assert cap==r['visits'] and cap>0
  if route=='PRIOR':assert cap==r['visits']==0
  if route=='VOTE_LOCK':assert lock and r['visits']<cap
  if full:
   edges=r['root']['edges']; ns={e['move']:e['n'] for e in edges}; cand=[c[0] for c in r['root']['candidates']];assert sorted(cand)==sorted(legal);assert sum(ns.values())==r['visits'];assert set(ns)<=set(cand)
   if route=='VOTE_LOCK':
    m=r['original'];n=ns.get(m,0);left=cap-r['visits'];assert all(n>=ns.get(a,0)+left for a in cand if a!=m)
   if cap:assert r['original']==r['root']['best']
 if not post:assert r['move']==r['original']
S={}
for lane,z in P['lanes'].items():
 g=pyspiel.load_game(z['game']);root=rows(lane,'root');games=rows(lane,'game');assert [r['job'] for r in root]==z['jobs']
 identities=Counter();arms={}
 for rr in root:
  j=rr['job'];s=replay(g,j['h'],j['fen']);assert set(rr['arms'])==set(z['arms'])
  for a,r in rr['arms'].items():validate(s,r,z['arms'][a],True)
  pairs={'L32_B32':('L32','B32'),'PL32_P32':('PL32','P32'),'PL16_P16':('PL16','P16')}
  if lane=='gomoku7':pairs.update(K47L32_K47_32=('K47L32','K47_32'),K47FULL32_K47POST32=('K47FULL32','K47POST32'))
  for name,(a,b) in pairs.items():
   match=rr['arms'][a]['move']==rr['arms'][b]['move'];assert match==rr['identity'][name];identities[name]+=int(match)
 for a in z['arms']:
  aa=[r['arms'][a] for r in root];c=cost(aa)
  c.update(agree_b32=sum(r['arms'][a]['move']==r['arms']['B32']['move'] for r in root),agree_b64=sum(r['arms'][a]['move']==r['arms']['B64']['move'] for r in root),replacement=sum(r['move']!=r['original'] for r in aa),proof_ms=sum(r['proof_ns'] for r in aa)/1e6)
  arms[a]=c
 for a,c in arms.items():c['vs_b32_saving_pct']=delta(c,arms['B32'])
 comp={}
 for a,b in [('B16','B32'),('L32','B32'),('P32','B32'),('PL32','P32'),('PL32','L32'),('PL16','B16'),('PL16','PL32'),('P16','B16'),('PL16','P16')]+([('K47_32','B32'),('K47L32','K47_32'),('K47POST32','K47_32'),('K47FULL32','K47POST32'),('K47FULL16','K47FULL32')] if lane=='gomoku7' else []):
  comp[a+'_vs_'+b]=delta(arms[a],arms[b])
 index={}
 for gg in games:
  j=z['jobs'][gg['id']];h=j['h'].copy();s=replay(g,h,j['fen']);k=(gg['id'],gg['arm'],gg['color']);assert k not in index;index[k]=gg
  assert len(gg['rows'])<=z['horizon']
  for r in gg['rows']:
   assert not s.is_terminal() and h==r['h'] and r['player']==s.current_player() and r['arm']==(gg['arm'] if r['player']==gg['color'] else 'B32')
   validate(s,r,z['arms'][r['arm']],False);h.append(r['move']);s.apply_action(r['move'])
  assert h==gg['history'];term=s.is_terminal()
  if lane=='go5' and len(h)>=120 and (not term or h[-2:]!=[25,25]):term=False
  assert term==gg['terminal'] and gg['returns']==(s.returns() if term else None)
 assert len(index)==len(z['game_ids'])*(1+2*len(z['game_arms']))
 gt={}
 for a in ['B32']+z['game_arms']:
  gg=[r for r in games if r['arm']==a];own=[r for x in gg for r in x['rows'] if r['player']==x['color']]
  vals=[(x['returns'][x['color']]+1)/2 for x in gg if x['terminal']]
  cens=len(gg)-len(vals); c=cost(own); c.update(games=len(gg),terminal=len(vals),wins=vals.count(1),draws=vals.count(.5),losses=vals.count(0),censored=cens,score_lower=sum(vals)/len(gg),score_upper=(sum(vals)+cens)/len(gg),calls_per_move=c['calls']/max(1,c['n']))
  if a!='B32':
   mirror=[]
   for x in gg:
    j=z['jobs'][x['id']];b=index[(x['id'],'B32',replay(g,j['h'],j['fen']).current_player())]
    mirror.extend(r for r in b['rows'] if r['player']==x['color'])
   bc=cost(mirror);c['mirror_cost']=bc;c['vs_mirror_saving_pct']=delta(c,bc);c['same_history_as_mirror']=sum(x['history']==index[(x['id'],'B32',replay(g,z['jobs'][x['id']]['h'],z['jobs'][x['id']]['fen']).current_player())]['history'] for x in gg)
  gt[a]=c
 S[lane]=dict(roots=len(root),root_queries=len(root)*len(arms),identities=dict(identities),arms=arms,contrasts=comp,games=gt,all_game_cost=cost([r for x in games for r in x['rows']]),all_root_cost=cost([r for x in root for r in x['arms'].values()]),game_count=len(games),game_terminal=sum(x['terminal'] for x in games))
 print(lane,'ROOTS',len(root),'QUERIES',S[lane]['root_queries'],'IDENTITY',dict(identities),'GAMES',len(games),S[lane]['game_terminal'],flush=True)
 for a,c in arms.items():
  print(a,c['calls'],c['visits'],round(c['wall_ms'],1),round(c['cpu_ms'],1),c['routes'],c['agree_b32'],c['agree_b64'],c['replacement'],flush=True)
 for a,c in gt.items():print('GAME',a,c['wins'],c['draws'],c['losses'],c['censored'],'calls',c['calls'],'moves',c['n'],'save',round((c.get('vs_mirror_saving_pct') or {}).get('calls') or 0,1),'same',c.get('same_history_as_mirror'),flush=True)
write_json(OUT/'SUMMARY.json',S)
print('AUDIT_OK',sum(v['root_queries'] for v in S.values()),sum(v['game_count'] for v in S.values()),sum(v['game_terminal'] for v in S.values()),sum(sum(v['identities'].values()) for v in S.values()))
