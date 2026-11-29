"""Measured early rescue contrast and scope; no refitting on test data."""
from paths89 import D,read
from data89 import labels
from collect89 import inputs,b
from fit89 import one,frozen,metrics,fm
from selector89 import raw
import collections as C,json
def main():
 doc,ref,_=inputs();m=read(D/'MODEL89.json');out={}
 for sp in ('TRAIN','CAL','TEST'):
  rs=labels(sp,D);bb=[frozen(r,'GEOM',doc,ref) for r in rs];kk=[frozen(r,'KX5',doc,ref) for r in rs]
  opp={};rows=[raw(r,doc,ref,b) for r in rs];rows=[r for r in rows if r]
  for mode in ('NEXT','FULL'):
   d=[r['z'][mode]['delta'] for r in rows];v=[x[0]-.01*(x[1]+x[2]) for x in d]
   opp[mode]=dict(n=len(v),help=sum(x[0]>0 for x in d),harm=sum(x[0]<0 for x in d),net_positive=sum(x>1e-12 for x in v),net_negative=sum(x< -1e-12 for x in v),mean=sum(v)/max(1,len(v)),oracle_gain=sum(max(0,x) for x in v)/max(1,len(v)))
  controls={a:[one(g['model'],r,g['spec'],doc,ref) for r in rs] for a,g in m['grammars'].items()};controls.update(GEOM=bb,KX5=kk)
  for a,aa in m['aliases'].items():controls[a]=controls[aa]
  summary={}
  for a,z in controls.items():
   ds=[x['net']-y['net'] for x,y in zip(z,bb)];dp=[x['d']-y['d'] for x,y in zip(z,bb)]
   summary[a]=dict(root=metrics(rs,z),family=fm(rs,z),vs_geom=dict(net=sum(ds)/len(ds),payoff=sum(dp)/len(dp),harm=sum(x<0 for x in dp),help=sum(x>0 for x in dp)),rescues=sum(x.get('rescued',False) for x in z))
  out[sp]=dict(opportunity=opp,summary=summary)
 (D/'DIAGNOSTIC89.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
 for sp,z in out.items():print(sp,'opportunities',z['opportunity'],flush=True)
 print('TEST',json.dumps({k:v for k,v in out['TEST']['summary'].items() if k in ('GEOM','KX5','CHOSEN','CAT','JOINT','ADD','GAUSS','DOWN','FEP','FULL_G','EVOLVED89')}),flush=True)
if __name__=='__main__':main()
