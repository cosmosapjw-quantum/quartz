from paths98 import *
import weights95 as mh
import copy
P=D/'MATHHARNESS98.json'
def save(s):mh.write(P,s)
def initial():
 s=read(P97/'MATHHARNESS97.json')
 assert s['history'][-1]['stage']=='97:C10' and sum(s['bank'].values())==16384
 s['origin98_parent']=sha(P97/'MATHHARNESS97.json')
 s['origin98_inactive_operator_authority']=str((P95.parent/'quartz_origin94_frg_20261130/CANDIDATES94.json').relative_to(ROOT))
 s['origin98_updates']=[]
 return s
def checkpoint(stage,reason):
 s=read(P) if P.exists() else initial()
 k='98:'+stage
 assert k not in [x['stage'] for x in s['history']]
 mh.stage(s,k,reason)
 save(s)
def update(eid,credit):
 s=read(P);mh.update(s,eid,credit);s['origin98_updates'].append(eid);s['bank']=mh.bank(s);save(s)
