"""Trace-based mechanism analysis, not a new test or selection rule."""
from plan76 import D,T,ARMS,read,sha
from collections import Counter,defaultdict
from pathlib import Path
import json,gzip,statistics as S
modes=('MAIN','ARCHIVE','NOVEL','TRANSFER')
pairs=[('AD','U8'),('AD','UM'),('AD','BO'),('UM','U8'),('BO','U8'),('AD','C0'),('C0','U8')]
out={};allarms=defaultdict(Counter);allpairs=defaultdict(Counter)
for m in modes:
 lock=read(D/(m+'_LOCK.json'));arms=defaultdict(Counter);pa=defaultdict(Counter)
 for f in lock['files']:
  p=D/f['file'];assert sha(p)==f['sha256']
  with gzip.open(p,'rt') as stream:
   for line in stream:
    z=json.loads(line)
    for k,g in z.items():
     c=arms[k];c['games']+=1
     for r in g['rows']:
      if r['arm']!='Q':continue
      c['Qmoves']+=1;c['Qcpu']+=r['cpu_ns'];c['Qwall']+=r['wall_ns'];c['Qnn']+=r['actual_nn'];c['Qvisits']+=r['visits']
      if 'budget76' not in r:c['certificate']+=1;continue
      d=r['budget76']['decision'];v=r['resident76'];n=d['visits'];assert n==r['visits']
      c['unresolved']+=1;c['cap_'+str(n)]+=1;c['extra_visits']+=n-4
      c['front']+=v['frontier'] is not None;c['anchor_change']+=r['played']!=d['anchor']
      t='low' if d['difficulty']<.33 else 'high' if d['difficulty']>=.67 else 'mid'
      c[t+'_n']+=1;c[t+'_visits']+=n;c[t+'_cpu']+=r['cpu_ns']
      c['price_updates']+=abs(d['price']-r['budget76']['next_price'])>1e-12
    for a,b in pairs:
     g,h=z[a],z[b];c=pa[a+'-'+b];c['games']+=1;c['trajectory_changed']+=g['history']!=h['history'];c['better_score']+=g['score2']>h['score2'];c['worse_score']+=g['score2']<h['score2'];c['score2_delta']+=g['score2']-h['score2']
     for x,y in zip(g['rows'],h['rows']):
      assert x['history']==y['history'] and x['arm']==y['arm']
      c['common_roots']+=1
      if x['arm']=='Q':
       c['common_Q']+=1;c['common_Q_nn_delta']+=x['actual_nn']-y['actual_nn'];c['common_Q_cpu_delta']+=x['cpu_ns']-y['cpu_ns'];c['common_Q_wall_delta']+=x['wall_ns']-y['wall_ns']
       if 'resident76' in x and 'resident76' in y:
        assert x['resident76']['prefix']==y['resident76']['prefix'];c['common_unresolved_prefix_equal']+=1
        c['cap_different']+=x['visits']!=y['visits']
        c['paths_different']+=x['resident76']['paths']!=y['resident76']['paths']
      if x['played']!=y['played']:
       c['first_divergence_'+x['arm']]+=1;break
     for key,rs in [('A',g['rows']),('B',h['rows'])]:
      sign=1 if key=='A' else -1
      for r in rs:
       if r['arm']=='Q':
        for field,tag in [('actual_nn','nn'),('cpu_ns','cpu'),('wall_ns','wall')]:c['trajectory_Q_'+tag+'_delta']+=sign*r[field]
 out[m]={'arms':dict(arms),'pairs':dict(pa)}
 for k,c in arms.items():allarms[k].update(c)
 for k,c in pa.items():allpairs[k].update(c)
out['ALL']={'arms':dict(allarms),'pairs':dict(allpairs)}
p=T/'MECHANISM.json';p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
for k,c in allarms.items():
 print(k,'Qmoves',c['Qmoves'],'cert',c['certificate'],'unres',c['unresolved'],'cap_hist',{k:v for k,v in c.items() if k.startswith('cap_')},'difficulty_visits',{t:(c[t+'_n'],c[t+'_visits']/c[t+'_n'] if c[t+'_n'] else None) for t in ('low','mid','high')},'price_updates',c['price_updates'],'front',c['front'])
for k,c in allpairs.items():print(k,dict(c))
