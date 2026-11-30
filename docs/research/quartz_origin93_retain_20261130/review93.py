"""Independent integer CAL recomputation and deterministic fit/identity review."""
from paths93 import *
from collect93 import locked
from fit93 import prior_rows,actual,fit
import json,collections as C,subprocess,math
def main():
 m=read(D/'CANDIDATES93.json');z=read(D/'MODEL93.json');v=C.defaultdict(lambda:[0,0,0]);n=0
 for e in locked(D,'CAL'):
  g=e['COMPACT_GEOM'];n+=1
  for a,r in e.items():v[a][0]+=r['score2'];v[a][1]+=r['payoff']-g['payoff'];v[a][2]+=r['own_nn']-g['own_nn']
 assert n==72 and len(v)==22
 vals={a:dict(score=x[0]/(2*n),d=x[1]/n,cost=x[2]/n,net=(x[1]-.01*x[2])/n) for a,x in v.items()};assert vals==z['cal']
 valid=[a for a in m['candidates'] if vals[a]['score']>=max(vals[x]['score'] for x in ('COMPACT_GEOM','SX2')) and vals[a]['net']>max(vals[x]['net'] for x in ('COMPACT_GEOM','SX2'))+1e-12];assert not valid and z['selected']=='COMPACT_GEOM'
 rs=prior_rows()+actual('HIST')+actual('TRAIN');assert len(rs)==487
 for a,g in m['candidates'].items():assert fit(rs,g['spec'])=={k:v for k,v in g.items() if k!='genes'}
 for f,commit in [('CANDIDATES93.json','21e7c20ac51f3bd9c3ecf8b2af68a2adceafdb83'),('MODEL93.json','013feaeedb206b8e6fa1c114b2ff753a113ff01e'),('RAPFI_MODEL93.json','e500389d438f9a33aef0928f3e3d141bdeb71aeb')]:assert subprocess.check_output(['git','show',commit+':'+str((D/f).relative_to(ROOT))])==(D/f).read_bytes()
 a=read(D/'AUDIT93.json');r=read(D/'RAPFI_AUDIT93.json')
 for f,h in a['sources'].items():assert sha(D/f)==h
 bi=read(D/'BINARY93.json');rb=read(D/'RAPFI_BINARY93.json')
 for f,h in bi['source'].items():assert sha(ROOT/f)==h
 assert sha(ROOT/'src/mcts_server/rapfi_k36.rs')==rb['source']
 B=Path.home()/'Dropbox/personal_projects/quartz_origin93_retain_backups'
 for f,h in [('mcts_native93',bi['binary']),('mcts_rapfi93',rb['binary'])]:assert sha(B/'bin'/f)==sha(T/f)==h
 n=0;ct=C.Counter()
 for s in ('HIST','TRAIN','CAL','TEST','ARENA','RAPFI_TRAIN','RAPFI_CAL','RAPFI_ARENA'):
  l=read(D/f'{s}_LOCK.json')
  for x in l['files']:assert sha(D/x['file'])==x['sha256'];n+=1
  if not s.startswith('RAPFI'):
   c=l['counts'];ct['nn']+=c['physical'];ct['new_games']+=c.get('new_games',c.get('games',0));ct['reused']+=c.get('reused_games',0)
 assert n==36 and ct==dict(nn=298502,new_games=8396,reused=1152),ct
 f=read(D/'INVALID_CAL93.json')
 for x in f['files']:assert sha(D/x['file'])==x['sha256']
 assert f['counts']==dict(episodes=34,games=748,physical=17820)
 rapfi=r['train']['screen_nn']+r['train']['pair_nn']+r['cal']['screen_nn']+r['cal']['pair_nn']+r['arena']['nn']+read(D/'RAPFI_LIVE93.json')['physical'];assert rapfi==494754
 print('REVIEW PASS 22 CAL arms exact,10 learned models exact refit, frozen model/source and binary hashes,36 completed shards plus6 invalid. NN 8396 new games,298522 actual NN incl20 dispatch; invalid748/17820 separate. Rapfi actual NNUE',rapfi,flush=True)
if __name__=='__main__':main()
