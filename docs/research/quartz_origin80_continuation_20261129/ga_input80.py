"""Use only current TRAIN terminal payoffs, no CAL/TEST/ARENA labels."""
from plan80 import D,T,read,sha
from data80 import rows
import json,hashlib
def main():
 p=read(D/'PLAN80.json');xs=rows('TRAIN',children=False);ids=[a for a in sorted(p['arms']) if a.startswith(('G','M','REVIVE_'))]
 assert len(ids)==40
 z=[]
 for a in ids:
  cases=[]
  for seed in p['seeds']:
   for geo in ('central','whole'):
    q=[r['arms'][a] for r in xs if r['seed']==seed and r['job']['geometry']==geo]
    assert q
    cases.append(round(1e6*sum(x['gain']-.01*x['extra'] for x in q)/len(q)))
  z.append([a,p['arms'][a]['genes'],cases])
 raw=json.dumps(z,separators=(',',':'))
 (D/'GA_INPUT80.json').write_text(raw)
 print('GA_INPUT_SHA',sha(D/'GA_INPUT80.json'),'TRAIN_LOCK',sha(T/'TRAIN_LOCK.json'),'PLAN',sha(D/'PLAN80.json'))
 print('GA_INPUT_JSON',raw)
if __name__=='__main__':main()
