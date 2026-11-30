from paths99 import *
import weights95 as mh
import copy
P=D/'MATHHARNESS99.json'
def save(s):mh.write(P,s)
def initial():
 s=read(P98/'MATHHARNESS98.json')
 assert s['history'][-1]['stage']=='98:C10' and sum(s['bank'].values())==16384
 s['origin99_parent']=sha(P98/'MATHHARNESS98.json')
 s['origin99_inactive_operator_authority']=str((P95.parent/'quartz_origin94_frg_20261130/CANDIDATES94.json').relative_to(ROOT))
 s['origin99_updates']=[]
 return s
def checkpoint(stage,reason):
 s=read(P) if P.exists() else initial()
 k='99:'+stage
 assert k not in [x['stage'] for x in s['history']]
 mh.stage(s,k,reason)
 save(s)
def update(eid,credit):
 s=read(P);mh.update(s,eid,credit);s['origin99_updates'].append(eid);s['bank']=mh.bank(s);save(s)
