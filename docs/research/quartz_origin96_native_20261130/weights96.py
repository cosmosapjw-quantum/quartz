from paths96 import *
import weights95 as mh
import copy
P=D/'MATHHARNESS96.json'
def save(s):mh.write(P,s)
def initial():
 s=read(P95/'MATHHARNESS95.json')
 assert s['history'][-1]['stage']=='C10' and sum(s['bank'].values())==16384
 s['origin96_parent']=sha(P95/'MATHHARNESS95.json')
 s['origin96_inactive_operator_authority']=str((P95.parent/'quartz_origin94_frg_20261130/CANDIDATES94.json').relative_to(ROOT))
 s['origin96_updates']=[]
 return s
def checkpoint(stage,reason):
 s=read(P) if P.exists() else initial()
 k='96:'+stage
 assert k not in [x['stage'] for x in s['history']]
 mh.stage(s,k,reason)
 save(s)
def update(eid,credit):
 s=read(P);mh.update(s,eid,credit);s['origin96_updates'].append(eid);s['bank']=mh.bank(s);save(s)
