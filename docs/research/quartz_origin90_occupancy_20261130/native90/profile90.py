"""Whole Rust-process allocation counts using prerecorded real NN replies.
Recording runs actual frozen NN inference; repetition replays those bytes, not new inference.
"""
from pathlib import Path
import sys,os,json,gzip,subprocess,hashlib,collections
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from paths90 import T,P89,sha
from bridge90 import CompactResident
from collect89 import load_eval,inputs,b
from selector89 import base
class Recorder(CompactResident):
 def __init__(self,ev):self.sent=[];super().__init__(ev,bin=T/'mcts_demo')
 def send(self,q):self.sent.append(json.loads(json.dumps(q)));super().send(q)
def main():
 hs=[];seen=set()
 for f in sorted((T.parent/'quartz_origin89_native_run_20261130').glob('ARENA_101_*.jsonl.gz')):
  with gzip.open(f,'rt') as z:
   for line in z:
    for r in json.loads(line)['NATIVE_GEOM']['rows']:
     h=tuple(r['history'])
     if r['arm']=='Q' and r['kind']=='CAP' and h not in seen:hs.append(list(h));seen.add(h)
     if len(hs)==6:break
    if len(hs)==6:break
  if len(hs)==6:break
 hs.extend([[36,12,31,22,16,24,1],[22,40,18,15,26,2]])
 assert len(hs)==8
 doc,ref,_=inputs();cb=lambda snap:base(snap,101,doc,ref,b);ev=load_eval(101)
 transcripts={};results={};actual=0
 for mode in ('full','compact'):
  with Recorder(ev) as s:
   rows=[]
   for h in hs:
    r=(s.native_geom if mode=='full' else s.compact_geom)(h,101,cb);rows.append(r)
   count=sum(x['actual_nn'] for x in rows);assert count==s.checked
   actual+=count
  assert s.sent[-1]==dict(cmd='quit')
  payload=s.sent[:-1];q=T/f'HEAP90_{mode}.input.jsonl'
  q.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in payload*100+[dict(cmd='quit')]))
  transcripts[mode]=q;results[mode]=rows
 assert ev.rows==actual
 fields=('move','cap','kind','proof','physical_nn','nn','visits','terminal_leaves','cache_receipt')
 for full,compact in zip(results['full'],results['compact']):
  assert all(full[k]==compact[k] for k in fields)
  if 'geom89' in full:
   assert full['geom89']==compact['geom89']
   assert compact['prefix87']['paths']==full['prefix87']['trace'][-1]['paths']
 summary=dict(binary=sha(T/'mcts_demo'),seed=101,histories=hs,unique_roots=8,recording_actual_nn=actual,
  repeated_roots_per_process=800,scope='whole Rust process; real NN replies prerecorded; Torch allocator excluded',runs={})
 for mode,q in transcripts.items():
  out=T/f'HEAP90_{mode}'
  assert not [x for x in T.glob(f'{out.name}.*') if x.suffix in ('.gz','.zst')]
  cmd=['heaptrack','--record-only','-o',str(out),str(T/'mcts_demo'),'--server']
  with q.open('rb') as src,open(D/f'HEAP90_{mode}.log','w') as err:
   r=subprocess.run(cmd,stdin=src,stdout=subprocess.DEVNULL,stderr=err,timeout=180)
  assert r.returncode==0,(mode,r.returncode)
  files=[x for x in T.glob(f'{out.name}.*') if x.suffix in ('.gz','.zst')];assert len(files)==1,files
  p=subprocess.run(['heaptrack_print','-f',str(files[0]),'-n','5'],capture_output=True,text=True,timeout=60)
  assert p.returncode==0,(mode,p.stderr)
  (D/f'HEAP90_{mode}.txt').write_text(p.stdout+'\n'+p.stderr)
  summary['runs'][mode]=dict(command=cmd,exit_code=r.returncode,transcript_sha256=sha(q),trace_file=str(files[0]),trace_sha256=sha(files[0]),
   counts_tail=p.stdout.splitlines()[-16:])
 (D/'HEAP90.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
 print(json.dumps(summary,indent=2,sort_keys=True),flush=True)
if __name__=='__main__':main()
