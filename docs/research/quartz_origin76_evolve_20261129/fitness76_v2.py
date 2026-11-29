from plan76 import D,T,read,sha
from collections import defaultdict,Counter
import gzip,json,math,sys
def rows(mode):
 with gzip.open(T/(mode+'_AUDIT.json.gz'),'rt') as f:q=json.load(f)
 assert q['lock_sha256']==sha(T/(mode+'_LOCK.json'));return q['rows']
def stats(r,arm):
 c=Counter()
 for x in r:c.update(x['arms'][arm])
 return dict(score=c['score2']/(2*c['games']),cpu=c['Qcpu']/c['Qmoves'],wall=c['Qwall']/c['Qmoves'],nn=c['Qnn']/c['Qmoves'],cpu_game=c['Qcpu']/c['games'],wall_game=c['Qwall']/c['games'],games=c['games'])
def fitness(mode):
 r=rows(mode);base=r if 'U8' in r[0]['arms'] else rows('G0');keys=sorted({(x['seed'],x['color']) for x in r})
 assert keys==sorted({(x['seed'],x['color']) for x in base}) and len(keys)==6
 arms=[p['id'] for p in read(D/('POP'+mode[1:]+'.json'))];out={}
 for a in arms:
  cs=[];detail=[]
  for key in keys:
   x=stats([z for z in r if (z['seed'],z['color'])==key],a);b=stats([z for z in base if (z['seed'],z['color'])==key],'U8')
   v=x['score']-.30*abs(math.log(x['cpu']/b['cpu']))-.15*abs(math.log(x['wall']/b['wall']))
   cs.append(v);detail.append(dict(key=key,point=x,reference=b,fitness=v))
  out[a]=dict(cases=cs,mean=math.fsum(cs)/len(cs),point=stats(r,a),case_details=detail)
 (T/('FITNESS'+mode[1:]+'.json')).write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
 print('COMPACT',json.dumps({k:dict(cases=v['cases']) for k,v in out.items()},separators=(',',':')),flush=True)
 print('RANK',[(a,round(v['mean'],6),round(v['point']['score'],5),round(v['point']['cpu']/1e6,4),round(v['point']['wall']/1e6,4)) for a,v in sorted(out.items(),key=lambda x:(-x[1]['mean'],x[0]))],flush=True)
def winner(n):
 out=[]
 for i in range(n):
  f=read(D/('FITNESS'+str(i)+'.json'));p=read(D/('POP'+str(i)+'.json'))
  out.extend(dict(**x,fitness=f[x['id']]['mean'],point=f[x['id']]['point']) for x in p)
 w=sorted(out,key=lambda v:(-v['fitness'],v['id']))[0]
 (D/'WINNER.json').write_text(json.dumps(w,sort_keys=True,indent=2)+'\n');print('WINNER',w)
def cal():
 r=rows('CAL');base=stats(r,'U8');out={}
 for mode in ('AD','UM','BO'):
  v=[]
  for t in (6,8,10):
   q=stats(r,mode+str(t));x=abs(math.log(q['cpu']/base['cpu']))+abs(math.log(q['wall']/base['wall']))
   v.append(dict(target=t,loss=x,point=q,cpu_ratio=q['cpu']/base['cpu'],wall_ratio=q['wall']/base['wall']))
  out[mode]=sorted(v,key=lambda q:(q['loss'],q['target']))
 z=dict(reference=base,targets={k:v[0]['target'] for k,v in out.items()},diagnostics=out,scope='CAL only measured CPU and wall per Q move; no score in target selection',lock=sha(T/'CAL_LOCK.json'))
 (D/'CALIBRATION.json').write_text(json.dumps(z,sort_keys=True,indent=2)+'\n');print('CALIBRATION',z)
if __name__=='__main__':
 if sys.argv[1]=='WINNER':winner(int(sys.argv[2]))
 elif sys.argv[1]=='CAL':cal()
 else:fitness(sys.argv[1])
