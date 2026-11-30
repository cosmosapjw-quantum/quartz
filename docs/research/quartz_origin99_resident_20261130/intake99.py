from paths99 import *
import paths98,collections as C,statistics
from data95 import lines,write_lines
def main():
 p=read(P98/'INTAKE98.json');q=paths98.RUN/'NN98.jsonl.gz';assert sha(q)==p['nn_data'];nn=list(lines(q))
 l=read(P98/'TARGETDEV_LOCK98.json');rows=[];exposure=C.Counter()
 for f in l['files']:
  path=P98/'evidence'/f['file'];assert sha(path)==f['sha256']
  if f['lane']!='RAPFI':continue
  for ep in lines(path):
   j=ep['job'];exposure[j['family']]+=len(ep['exposures'])
   for r in ep['pairs']:
    a=r['actual'];z=a['receipt']['target98']
    assert z['incumbent']==r['cont0']['forced'] and z['rival']==r['cont1']['forced']
    rows.append(dict(job=j,color=ep['color'],history=r['history'],inc=z['incumbent'],rival=z['rival'],cell=r['cell'],post=r['post'],prob=r['prob'],dy=r['dy'],df=r['df'],extra=r['extra']))
 assert len(nn)==116 and len(rows)==105
 write_lines(RUN/'NN_LABELS99.jsonl.gz',nn);dump(RUN/'RAP_LABELS99.json',dict(rows=rows,exposures=dict(exposure)))
 t=read(P98/'TELESCOPE98.json');assert t['counts']['changed']==50
 for f in t['files']:assert sha(P98/'evidence'/f['file'])==f['sha256']
 dump(D/'INTAKE99.json',dict(nn=sha(RUN/'NN_LABELS99.jsonl.gz'),rap=sha(RUN/'RAP_LABELS99.json'),old_nn=p['nn_data'],old_target=sha(P98/'TARGETDEV_LOCK98.json'),old_telescope=sha(P98/'TELESCOPE98.json'),nn_rows=len(nn),nn_challengers=sum(r['challenger'] is not None for r in nn),rap_pairs=len(rows),rap_exposures=sum(exposure.values()),scope='reuse exact forced continuation labels; replay new resident observation on same state; no duplicate independent credit'))
 print(read(D/'INTAKE99.json'))
if __name__=='__main__':main()
