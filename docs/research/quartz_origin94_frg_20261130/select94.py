from paths94 import *
from collect94 import locked
import json,collections as C

def run():
 m=read(D/'CANDIDATES94.json');l=read(T/'CAL_LOCK.json');assert l['candidates']==sha(D/'CANDIDATES94.json') and l['model'] is None
 v=C.defaultdict(lambda:[0,0,0]);n=0
 for ep in locked(T,'CAL'):
  n+=1;g=ep['COMPACT_GEOM']
  for a,z in ep.items():v[a][0]+=z['score2'];v[a][1]+=z['payoff']-g['payoff'];v[a][2]+=z['own_nn']-g['own_nn']
 assert n==72
 vals={a:dict(score=x[0]/(2*n),d=x[1]/n,cost=x[2]/n,net=(100*x[1]-x[2])/(100*n)) for a,x in v.items()}
 valid=[a for a in m['candidates'] if vals[a]['score']>=max(vals[x]['score'] for x in ('COMPACT_GEOM','SX2')) and (100*v[a][1]-v[a][2])>max(100*v[x][1]-v[x][2] for x in ('COMPACT_GEOM','SX2'))]
 sel=max(valid,key=lambda a:(vals[a]['net'],-vals[a]['cost'],a)) if valid else 'COMPACT_GEOM'
 z=dict(selected=sel,cal=vals,candidates=sha(D/'CANDIDATES94.json'),cal_lock=sha(T/'CAL_LOCK.json'),selector=sha(D/'select94.py'),integer_sums=dict(v),episodes=n)
 (D/'MODEL94.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('SELECT94',sel,'CAL',vals,flush=True)
if __name__=='__main__':run()
