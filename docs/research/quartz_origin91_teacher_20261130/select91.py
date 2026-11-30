from paths91 import *
from policy91 import metrics
import gzip,json,collections as C
def run():
 p=read(D/'PLAN91.json');m=read(D/'CANDIDATES91.json');l=read(T/'CAL_LOCK.json');assert l['candidates']==sha(D/'CANDIDATES91.json') and l['model'] is None and l['arms']==m['cal_arms']
 ss=C.defaultdict(list);scores=C.defaultdict(list);seen=set()
 for z in l['files']:
  f=T/z['file'];assert sha(f)==z['sha256']
  for ep in map(json.loads,gzip.open(f,'rt')):
   a=ep['COMPACT_GEOM'];j=a['job'];key=(j['id'],a['seed'],a['color']);assert key not in seen and j['split']=='CAL';seen.add(key)
   fam=str(j['family'])
   for k,v in ep.items():
    ss[k].append((fam,v['payoff']-a['payoff'],v['own_nn']-a['own_nn']));scores[k].append(v['score2']/2)
 assert len(seen)==96
 vals={k:dict(metrics(v),score=sum(scores[k])/len(scores[k])) for k,v in ss.items()}
 # Identical teacher representations excluded from selection duplicates. Require no observed score loss vs G.
 refs=['COMPACT_GEOM','COMPACT_T'];ref=max((a for a in refs if vals[a]['score']>=vals['COMPACT_GEOM']['score']),key=lambda a:(vals[a]['net'],a=='COMPACT_GEOM'))
 valid=[a for a in m['candidates'] if vals[a]['score']>=vals['COMPACT_GEOM']['score'] and vals[a]['net']>vals[ref]['net']+1e-12]
 selected=max(valid,key=lambda a:(vals[a]['net'],-vals[a]['cost'],a)) if valid else ref
 # Confirm fixed reference, best native mutation, candidate(s) and ablations. No TEST used.
 arms=list(dict.fromkeys(['COMPACT_GEOM','FULL_G','NATIVE_T','COMPACT_T','KX5',m['native_best'],selected,'H00','H01','H02','H03','H04','H05','H06','H07',m['evolved'],'ACQ_FIRST','ACQ_ENTROPY','ACQ_EPI']))
 z=dict(selected=selected,reference=ref,cal=vals,arena_arms=arms,candidates=sha(D/'CANDIDATES91.json'),cal_lock=sha(T/'CAL_LOCK.json'),rule=p['cal_rule'],selector=sha(D/'select91.py'))
 (D/'MODEL91.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('SELECTED',selected,'reference',ref,'arena',len(arms))
 for a,v in sorted(vals.items(),key=lambda a:-a[1]['net']):print(a,v)
if __name__=='__main__':run()
