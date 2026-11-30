from native_incumbent import *
p=json.loads((OUT/'PLAN.json').read_text())
assert p['source']==sha(D/'native_incumbent.py') and p['proof_binary']==sha(PROOF) and p['native_binary']==sha(NATIVE)
def read_mode(m):
 f=OUT/(m+'.jsonl');l=json.loads((OUT/(m+'_LOCK.json')).read_text());a=[json.loads(x) for x in f.open()]
 assert l['plan']==sha(OUT/'PLAN.json') and l['raw']==sha(f) and l['rows']==len(a)
 return a
r=read_mode('root');gg=read_mode('game')
assert [x['job'] for x in r]==p['jobs']
g=pyspiel.load_game(GAMES['gomoku7'])
def check(h,a):
 assert outcome(h) is None
 s=replay(g,h);assert not s.is_terminal() and a['move'] in s.legal_actions()
 assert 0<=a['calls']<=33 and a['wall_ns']>=0 and a['cpu_ns']>=0
 if 'proof_receipt' in a:
  z=a['proof_receipt'];gate=z['cold']['receipt']['gate'];cert=z['cert'];m=gate if gate is not None else cert
  if m is not None:assert a['calls']==0 and a['move']==m
def cost(v):return dict(n=len(v),calls=sum(x['calls'] for x in v),visits=sum(x['visits'] for x in v),wall_ms=sum(x['wall_ns'] for x in v)/1e6,cpu_ms=sum(x['cpu_ns'] for x in v)/1e6,routes=dict(Counter(x['route'] for x in v)))
def pct(a,b):return {k:100*(1-a[k]/b[k]) if b[k] else None for k in ('calls','wall_ms','cpu_ms')}
for x in r:
 assert set(x['arms'])==set(ARMS)
 for a in x['arms'].values():check(x['job']['h'],a)
 for a in ('MATCH_GATE32','MATCH_POST32'):
  assert x['arms'][a]['calls']==x['arms']['MATCH_GATE32']['calls']
 # Proof-matched arms and incumbent must agree on identical K47 gates/certificates.
 if x['arms']['MATCH_GATE32']['calls']==0:
  assert all(x['arms'][a]['calls']==0 and x['arms'][a]['move']==x['arms']['MATCH_GATE32']['move'] for a in ARMS[1:])
A={}
for arm in ARMS:
 v=[x['arms'][arm] for x in r];a=cost(v)
 a.update(agree_b32=sum(x['arms'][arm]['move']==x['arms']['B32']['move'] for x in r),agree_geom=sum(x['arms'][arm]['move']==x['arms']['COMPACT_GEOM']['move'] for x in r))
 A[arm]=a
for a in A.values():a['vs_b32_saving_pct']=pct(a,A['B32'])
U=[x for x in r if x['arms']['MATCH_GATE32']['calls']>0];nonproof={a:cost([x['arms'][a] for x in U]) for a in ARMS}
index={}
for x in gg:
 h=p['jobs'][x['id']]['h'].copy();k=x['id'],x['arm'],x['color'];assert k not in index;index[k]=x
 for a in x['rows']:
  assert h==a['h'] and a['side']==1-2*(len(h)%2) and a['arm']==(x['arm'] if a['side']==x['color'] else 'B32');check(h,a);h.append(a['move'])
 assert h==x['history'] and outcome(h)==x['winner'] and outcome(h) is not None
 s=replay(g,h);assert s.is_terminal() and s.returns()[0]==x['winner']
assert len(index)==len(p['game_ids'])*(1+2*(len(ARMS)-1))
B={}
for a in ARMS:
 v=[x for x in gg if x['arm']==a];own=[rr for x in v for rr in x['rows'] if rr['side']==x['color']];c=cost(own);c.update(games=len(v),wins=sum(x['winner']==x['color'] for x in v),draws=sum(x['winner']==0 for x in v),losses=sum(x['winner']==-x['color'] for x in v))
 if a!='B32':
  mirror=cost([rr for x in v for rr in index[(x['id'],'B32',1)]['rows'] if rr['side']==x['color']]);c['mirror_saving_pct']=pct(c,mirror)
 B[a]=c
S=dict(roots=len(r),root_queries=len(r)*len(ARMS),nonproof_roots=len(U),arms=A,nonproof=nonproof,games=B,game_count=len(gg),total_calls=sum(x['calls'] for r0 in r for x in r0['arms'].values())+sum(x['calls'] for g0 in gg for x in g0['rows']),total_game_moves=sum(len(x['rows']) for x in gg))
write_json(OUT/'SUMMARY.json',S)
for a in ARMS:print(a,A[a], 'NONPROOF',nonproof[a]['calls'],'GAME',B[a])
print('NATIVE_AUDIT_OK',len(r),len(U),len(gg),S['total_calls'],S['total_game_moves'])
