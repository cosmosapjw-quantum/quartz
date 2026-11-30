from paths92 import *
import gzip,json,collections as C
def run():
 p=read(D/'PLAN92.json');m=read(D/'CANDIDATES92.json');l=read(T/'CAL_LOCK.json');assert l['candidates']==sha(D/'CANDIDATES92.json') and l['model'] is None and l['arms']==m['cal_arms']
 ss=C.defaultdict(lambda:C.defaultdict(lambda:[0,0,0,0]));seen=set()
 for z in l['files']:
  f=T/z['file'];assert sha(f)==z['sha256']
  for ep in map(json.loads,gzip.open(f,'rt')):
   a=ep['COMPACT_GEOM'];j=a['job'];key=(j['id'],a['seed'],a['color']);assert key not in seen and j['split']=='CAL';seen.add(key);fam=str(j['family'])
   for k,v in ep.items():
    x=ss[k][fam];x[0]+=v['payoff']-a['payoff'];x[1]+=v['own_nn']-a['own_nn'];x[2]+=v['score2'];x[3]+=1
 assert len(seen)==72
 vals={}
 for k,fs in ss.items():
  assert len(fs)==12 and all(x[3]==6 for x in fs.values())
  d=sum(x[0] for x in fs.values())/72;c=sum(x[1] for x in fs.values())/72;s=sum(x[2] for x in fs.values())/144
  vals[k]=dict(d=d,cost=c,net=d-.01*c,score=s,families=12,episodes=72)
 ref=max((k for k in ('COMPACT_GEOM','COMPACT_T') if vals[k]['score']>=vals['COMPACT_GEOM']['score']),key=lambda k:(vals[k]['net'],k=='COMPACT_GEOM'))
 valid=[k for k in m['candidates'] if vals[k]['score']>=vals['COMPACT_GEOM']['score'] and vals[k]['net']>vals[ref]['net']+1e-12]
 selected=max(valid,key=lambda k:(vals[k]['net'],-vals[k]['cost'],k)) if valid else ref
 z=dict(selected=selected,reference=ref,cal=vals,arena_arms=m['cal_arms'],candidates=sha(D/'CANDIDATES92.json'),cal_lock=sha(T/'CAL_LOCK.json'),rule=p['cal_rule'],selector=sha(D/'select92.py'))
 (D/'MODEL92.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('SELECTED',selected,'reference',ref,'arena',len(z['arena_arms']))
 for a,v in sorted(vals.items(),key=lambda a:-a[1]['net']):print(a,v)
if __name__=='__main__':run()
