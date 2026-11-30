from paths93 import *
from rapfi93 import *
from audit_rapfi88 import row
def main():
 p=setup();ep=next(x for x in e.raw(P88/'RAPFI_TRAIN_0.jsonl.gz') if x['pair']);j=ep['job'];h=ep['pair']['history'];c=ep['color']
 with Server(p['binary']) as s:
  lo=post(s,h,j,'POST_STOP');hi=post(s,h,j,'POST_ALWAYS')
  assert lo['post93']['prefix']==hi['post93']['prefix'] and lo['nn']<=hi['nn']
  q64=oldsearch(s,h,j,True,64);q96=oldsearch(s,h,j,True,96)
  assert lo['move']==q64['move'] and lo['nn']==q64['nn'] and e.votes(lo['receipt']['result'])==q64['votes']
  row(q64,h,c,64);row(q96,h,c,96)
 e.BIN=T/'mcts_rapfi88'
 with Old(e.BIN) as s:
  a=oldsearch(s,h,j,True,64);b=oldsearch(s,h,j,True,96)
  for x,y in ((a,q64),(b,q96)):
   assert all(x[k]==y[k] for k in ('move','nn','visits','votes','gate','kind','original_move','replacement'))
 z=dict(history=h,stage=lo['post93']['prefix']['root_nn'],stop=lo['nn'],extend=hi['nn'],physical=sum(x['nn'] for x in (lo,hi,q64,q96,a,b)),legacy64=q64['move'],legacy96=q96['move'],staged=hi['move'])
 (D/'RAPFI_LIVE93.json').write_text(json.dumps(z,indent=2)+'\n');print('RAPFI LIVE',z)
if __name__=='__main__':main()
