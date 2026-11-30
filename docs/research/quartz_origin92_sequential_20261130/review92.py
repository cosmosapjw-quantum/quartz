"""Orthogonal provenance, whole-game CAL selection, execution-accounting review."""
from pathlib import Path
import collections as C,hashlib,json,gzip,subprocess,math
D=Path(__file__).resolve().parent;R=D.parents[2];T=R.parent/'quartz_origin92_sequential_run_20261130'
B=Path.home()/'Dropbox/personal_projects/quartz_origin92_sequential_backups'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(*a):return subprocess.check_output(['git','-C',str(R),*a])
def run():
 a=read(D/'AUDIT92.json');m=read(D/'MODEL92.json');c=read(D/'CANDIDATES92.json');p=read(D/'PLAN92.json');bi=read(D/'BINARY92.json');ar=read(D/'ARENA_SPEC92.json')
 for f,h in bi['source'].items():assert sha(R/f)==h,f
 assert sha(T/'mcts_native92')==bi['binary']==sha(B/'bin/mcts_native92')
 assert sha(T/'mcts_frozen91')==bi['frozen']
 for f,h in a['sources'].items():assert sha(D/f)==h,f
 for name,rev in [('CANDIDATES92.json','d02dd180e73561c29cf09cd8ca7b3a2bfadcfe5e'),('MODEL92.json','1138f03b0d55442a76c70a2e4c122226b485e965'),('ARENA_SPEC92.json','1138f03b0d55442a76c70a2e4c122226b485e965')]:
  assert git('show',rev+':'+str((D/name).relative_to(R)))==(D/name).read_bytes()
 for f in ('src/mcts_server/geom89_coeff.rs','src/mcts_server/teacher91_coeff.rs'):
  assert git('show',p['parent']+':'+f)==(R/f).read_bytes()
 l=read(D/'CAL_LOCK.json');assert sha(D/'CAL_LOCK.json')==m['cal_lock'];ss=C.defaultdict(lambda:C.defaultdict(lambda:[0,0,0,0]))
 for z in l['files']:
  f=D/z['file'];assert sha(f)==z['sha256']
  for ep in map(json.loads,gzip.open(f,'rt')):
   base=ep['COMPACT_GEOM'];family=str(base['job']['family'])
   for k,g in ep.items():
    v=ss[k][family];v[0]+=g['payoff']-base['payoff'];v[1]+=g['own_nn']-base['own_nn'];v[2]+=g['score2'];v[3]+=1
 vals={}
 for k,fs in ss.items():
  assert len(fs)==12 and all(x[3]==6 for x in fs.values())
  d=sum(x[0] for x in fs.values())/72;n=sum(x[1] for x in fs.values())/72;s=sum(x[2] for x in fs.values())/144
  vals[k]=dict(d=d,cost=n,net=d-p['price']*n,score=s)
  for f,v in vals[k].items():assert math.isclose(v,m['cal'][k][f],abs_tol=1e-14)
 ref=max((k for k in ('COMPACT_GEOM','COMPACT_T') if vals[k]['score']>=vals['COMPACT_GEOM']['score']),key=lambda k:(vals[k]['net'],k=='COMPACT_GEOM'))
 valid=[k for k in c['candidates'] if vals[k]['score']>=vals['COMPACT_GEOM']['score'] and vals[k]['net']>vals[ref]['net']+1e-12]
 selected=max(valid,key=lambda k:(vals[k]['net'],-vals[k]['cost'],k)) if valid else ref
 assert ref==m['reference']=='COMPACT_GEOM' and selected==m['selected']==ar['selected']=='SX1'
 assert ar['arms']==m['arena_arms']+['NATIVE_SELECTED','COMPACT_SELECTED']
 n=games=calls=reuse=0
 for sp in ('SMOKE','RETAINED','HIST','TRAIN','CAL','TEST','ARENA'):
  lock=read(D/f'{sp}_LOCK.json');z=lock['counts']
  for f in lock['files']:assert sha(D/f['file'])==f['sha256'];n+=1
  games+=z.get('new_games',z.get('games',0));calls+=z['physical'];reuse+=z.get('reused_games',0)
 assert (n,games,calls,reuse)==(37,11996,471286,3862)
 calls+=read(D/'LIVE92.json')['counts']['physical']+read(D/'LEGACY92.json')['counts']['physical'];assert calls==473501
 fail=read(D/'FAILED_CAL_COST92.json');assert fail['counts']=={'episodes':33,'games':660,'physical':16263}
 for f in fail['files']:assert sha(D/f['file'])==f['sha256']
 assert a['arenas']['ARENA']['counts']['parity_SX1']==a['arenas']['ARENA']['counts']['parity_SX2']==384
 print('REVIEW92 PASS exact CAL integer family recomputation 20 arms, selected SX1, no holdout selection; immutable model/source/binary identity, 37 complete raw shards+6 unique failed shards; old coefficients unchanged')
 print('completed successful tranche',games,'new games',calls,'physical NN incl LIVE and LEGACY; reused records',reuse)
 print('failed CAL known extra lower bound',fail['counts'],'total known lower bound',games+660,calls+16263)
 print('Scope: same-context source review and orthogonal deterministic check, no independent native subagent reviewer; finite parity not universal theorem, trusted fallback, dynamic config parsed per request; retrospective stage labels, separate continuation/occupancy, no causal generalization.')
if __name__=='__main__':run()
