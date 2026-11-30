from paths96 import *
import live95
from data95 import lines
import gzip,multiprocessing as mp,collections as C
from concurrent.futures import ProcessPoolExecutor
def worker(i):
 p=read(D/'PLAN96.json');_,_,r=live95.load();safe=live95.safe
 assert r['binary_sha256']==p['rapfi_binary']
 jobs=[j for j in p['rapfi'] if j['split']=='DEV'][i::2];f=RUN/f'RAPDEV_{i}.jsonl.gz';assert not f.exists();ct=C.Counter()
 with safe.Server(r['binary']) as s,gzip.open(f,'wt',compresslevel=3) as out:
  for j in jobs:
   for c in j['color_order']:
    z=safe.collect(s,j,c,{'scan_max':40});pair=z['pair'];ct['exposures']+=1;ct['calls']+=sum(x['nn'] for x in z['screen'])
    if pair:
     assert pair['lo']['request']['history']==pair['history']==pair['hi']['request']['history']
     assert pair['delta'][1]==pair['root_delta']+pair['future_delta']
     assert pair['same']==(pair['lo']['move']==pair['hi']['move'])
     if pair['same']:assert pair['delta'][0]==pair['future_delta']==0
     ct['pairs']+=1;ct['changed']+=int(not pair['same']);ct['calls']+=pair['nn'];ct['continuations']+=1+int(not pair['same'])
    out.write(json.dumps(z,separators=(',',':'),allow_nan=False)+'\n');out.flush()
 print('RAPDEV',i,dict(ct),flush=True);return dict(file=f.name,sha256=sha(f),counts=dict(ct))
def main():
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,range(2)))
 dump(D/'RAPDEV_LOCK.json',dict(files=fs,plan=sha(D/'PLAN96.json'),source=sha(Path(__file__))))
if __name__=='__main__':main()
