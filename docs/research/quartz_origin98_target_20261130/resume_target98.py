from paths98 import *
from dev_target98 import *
import ast,re
def main():
 oldlog=(RUN/'TARGETDEV98_FIRST_FAILURE.log').read_text();fs=[]
 for seed,i,z in re.findall(r"NN_PARITY98 (\d+) (\d+) (\{[^\n]+\})",oldlog):
  c=ast.literal_eval(z);f=RUN/f'PARITY_{seed}_{i}.jsonl.gz';rows=list(lines(f))
  assert len(rows)==c['pairs'] and all(r['native']==r['reference'] for r in rows)
  by={}
  for r in rows:
   key=tuple(r['history']);q=r['native'];assert key not in by or by[key]==q[1];by[key]=q[1]
  assert sum(2*r['native'][1] for r in rows)+sum(by.values())==c['calls']
  fs.append(dict(file=f.name,sha256=sha(f),counts=c,lane='NN'))
 assert len(fs)==6
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs+=list(ex.map(rap_worker,(0,1)))
 ct={}
 for lane in ('NN','RAPFI'):
  z=C.Counter()
  for f in fs:
   if f['lane']==lane:z.update(f['counts'])
  ct[lane]=dict(z)
 dump(D/'TARGETDEV_LOCK98.json',dict(files=fs,counts=ct,source=sha(D/'dev_target98.py'),resume=sha(Path(__file__)),audit=sha(D/'rap98.py'),binary=sha(NATIVE98),plan=sha(D/'PLAN98.json'),prior_failure=sha(RUN/'TARGETDEV98_FIRST_FAILURE.log')))
 print('TARGETDEV_COMPLETE',ct,flush=True)
if __name__=='__main__':main()
