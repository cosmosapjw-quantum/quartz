from paths88 import D,T,P87,read
from data83 import raw
from rapfi87 import e
import sys,json
def call(s,h,seed,cap,table=None,opt=False):
 req=dict(cmd='research_rapfi_k48',history=h,seed=seed,cap=cap,horizons=table,lock=True,trace=False)
 if opt:req['budget88']=True
 return s.request(req),req
def validate(a,q):
 assert 'error' not in a and a['history']==q['history'] and a['seed']==q['seed']
 z=dict(a)
 if a['original_move'] is not None:z['best']=a['original_move']
 e.check(z,dict(q,cmd='research_rapfi_k36'))
 return a
def semantic(a):
 return (a['best'],a['NN_calls'],a['visits'],e.votes(a['result']),e.votes(a['probe']),a['bin'],a['partial']['bounds'])
if __name__=='__main__':
 old=sys.argv[1]=='red'
 # Actual pre-existing unresolved board, not a synthetic evaluator.
 x=next(x for x in raw(P87/'RAPFI_TRAIN_0.jsonl.gz') if x['pair']);h=x['pair']['history'];seed=e.seed(x['job'],len(h));nn=0
 e.BIN=T/('mcts_rapfi84' if old else 'mcts_rapfi88')
 with e.Server(e.BIN) as s:
  a,q=call(s,h,seed,64,opt=True)
  if old:assert 'error' in a and 'budget88' in a['error'];print('old rejects opt-in64',a)
  else:
   validate(a,q);nn+=a['NN_calls'];assert a['cap']==64
   for cap in (64,80,96):
    f,q=call(s,h,seed,cap,opt=cap==64);validate(f,q)
    t,q=call(s,h,seed,None,[cap]*8,opt=True);validate(t,q);assert semantic(f)==semantic(t)
    nn+=f['NN_calls']+t['NN_calls'];print('native table parity',cap,'move',f['best'],'calls',f['NN_calls'])
   a,q=call(s,h,seed,64);assert 'error' in a
   a,q=call(s,h,seed,None,[64]*7+[32],opt=True);assert 'error' in a
 if not old:
  e.BIN=T/'mcts_rapfi84';old_sem={}
  with e.Server(e.BIN) as s:
   for cap in (80,96):
    a,q=call(s,h,seed,cap);validate(a,q);old_sem[cap]=semantic(a);nn+=a['NN_calls']
  e.BIN=T/'mcts_rapfi88'
  with e.Server(e.BIN) as s:
   for cap in (80,96):
    a,q=call(s,h,seed,cap);validate(a,q);assert semantic(a)==old_sem[cap];nn+=a['NN_calls']
  print('actual Rapfi legacy parity and opt-in table PASS',nn,'physical NNUE')
