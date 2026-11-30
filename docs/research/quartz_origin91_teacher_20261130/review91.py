"""Bounded orthogonal provenance/selection review. No refit or selection from TEST."""
from pathlib import Path
import collections as C
import gzip,hashlib,json,subprocess,math
D=Path(__file__).resolve().parent
R=D.parents[2]
B=Path.home()/'Dropbox/personal_projects/quartz_origin91_teacher_backups'
T=R.parent/'quartz_origin91_teacher_run_20261130'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def git(*a):return subprocess.check_output(['git','-C',str(R),*a])
def main():
 audit=read(D/'AUDIT91.json'); plan=read(D/'PLAN91.json'); model=read(D/'MODEL91.json'); cand=read(D/'CANDIDATES91.json'); binary=read(D/'BINARY91.json')
 assert sha(T/'mcts_demo')==binary['binary']==sha(B/'bin/mcts_demo')
 for k,v in binary['source'].items():assert sha(R/k)==v,k
 for k,v in audit['sources'].items():assert sha(D/k)==v,k
 assert git('show','aa764599a518b5063fc302c52ee123e18f8e2324:'+str((D/'CANDIDATES91.json').relative_to(R)))==(D/'CANDIDATES91.json').read_bytes()
 assert git('show','51cbdd7c0ef614bf45c851d2b4e6b31d8059b68e:'+str((D/'MODEL91.json').relative_to(R)))==(D/'MODEL91.json').read_bytes()
 assert git('show','985c85b0ad06840b5ecb58619ee6745fa7568c4c:src/mcts_server/geom89_coeff.rs')==(R/'src/mcts_server/geom89_coeff.rs').read_bytes()
 lock=read(D/'CAL_LOCK.json');assert sha(D/'CAL_LOCK.json')==model['cal_lock']
 counts=C.defaultdict(lambda:C.defaultdict(lambda:[0,0,0,0]))
 for z in lock['files']:
  p=D/z['file'];assert sha(p)==z['sha256']
  for ep in map(json.loads,gzip.open(p,'rt')):
   g=ep['COMPACT_GEOM'];f=str(g['job']['family'])
   for k,v in ep.items():
    a=counts[k][f];a[0]+=v['payoff']-g['payoff'];a[1]+=v['own_nn']-g['own_nn'];a[2]+=v['score2'];a[3]+=1
 vals={}
 for k,fs in counts.items():
  assert len(fs)==16 and all(v[3]==6 for v in fs.values())
  d=sum(v[0] for v in fs.values())/96;c=sum(v[1] for v in fs.values())/96;s=sum(v[2] for v in fs.values())/192
  vals[k]={'d':d,'cost':c,'net':d-plan['price']*c,'score':s}
  for a,x in vals[k].items():assert math.isclose(x,model['cal'][k][a],abs_tol=1e-12)
 ref=max((k for k in ('COMPACT_GEOM','COMPACT_T') if vals[k]['score']>=vals['COMPACT_GEOM']['score']),key=lambda k:(vals[k]['net'],k=='COMPACT_GEOM'))
 valid=[k for k in cand['candidates'] if vals[k]['score']>=vals['COMPACT_GEOM']['score'] and vals[k]['net']>vals[ref]['net']+1e-12]
 assert not valid and model['selected']==ref=='COMPACT_GEOM'
 n=games=calls=0
 for split in ('SMOKE','HIST','TRAIN','CAL','TEST','ARENA'):
  l=read(D/(split+'_LOCK.json')); assert l['binary']==binary['binary']
  for z in l['files']:
   assert sha(D/z['file'])==z['sha256'];n+=1
  games+=l['counts']['games'];calls+=l['counts']['physical']
 assert n==31 and games==12544
 calls+=read(D/'LIVE91.json')['counts']['nn'];assert calls==524974
 print('REVIEW PASS: exact pre-CAL/pre-TEST model bytes; original GEOM coefficients unchanged; independently recomputed all 20 CAL arms from integer game sums; no eligible improvement; 31 raw archives; games',games,'physical NN incl LIVE',calls)
 print('CAL selected',ref,'actual candidate condition strict net improvement over best score-eligible reference; no TEST involved')
 print('Scope: orthogonal script + same-model source review; not independent model review. Trusted fallback callback; numerical guard empirical; risk payoff SD only; retrospective acquisition not budget-matched.')
if __name__=='__main__':main()
