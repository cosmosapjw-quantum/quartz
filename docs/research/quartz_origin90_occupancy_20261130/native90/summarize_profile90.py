"""Resume existing successful heaptrack recordings; never regenerate neural replies."""
from pathlib import Path
import json,re,hashlib,gzip,shutil
D=Path(__file__).resolve().parent
ROOT=D.parents[3]
T=Path('/home/cosmosapjw/quantum/research/quartz_origin90_occupancy_run_20261130')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 batches={};runs={};nn=0
 for mode in ('full','compact'):
  q=T/f'HEAP90_{mode}.input.jsonl';messages=[json.loads(x) for x in q.read_text().splitlines()]
  assert messages[-1]=={'cmd':'quit'} and (len(messages)-1)%100==0
  n=(len(messages)-1)//100;batch=messages[:n]
  assert all(messages[i*n:(i+1)*n]==batch for i in range(100))
  batches[mode]=batch
  calls=sum(x['cmd']=='k47_eval_reply' for x in batch);nn+=calls
  txt=(D/f'HEAP90_{mode}.txt').read_text()
  allocations=int(re.search(r'calls to allocation functions: (\d+)',txt)[1])
  temporary=int(re.search(r'temporary memory allocations: (\d+)',txt)[1])
  peak=re.search(r'peak heap memory consumption: (.+)',txt)[1].strip()
  trace=T/f'HEAP90_{mode}.zst';assert trace.is_file()
  shutil.copyfile(trace,D/trace.name)
  packed=D/(q.name+'.gz');packed.write_bytes(gzip.compress(q.read_bytes(),mtime=0))
  runs[mode]=dict(allocations=allocations,temporary_allocations=temporary,peak_heap_print=peak,
   roots=800,recording_nn=calls,trace=trace.name,trace_sha256=sha(trace),transcript=packed.name,
   transcript_sha256=sha(q),packed_sha256=sha(packed),profiler_exit=0,print_exit=0)
 a=[{k:v for k,v in x.items() if k!='compact90'} for x in batches['compact']]
 assert a==batches['full']
 histories=[x['history'] for x in a if x['cmd']=='research_gomoku7_origin76'];assert len(histories)==8
 z=dict(binary=sha(T/'mcts_demo'),k47_nn=sha(ROOT/'src/mcts_server/k47_nn.rs'),seed=101,histories=histories,
  unique_roots=8,recording_actual_nn=nn,repetitions=100,
  transcript_reply_identity=True,
  scope='whole Rust process including proof, tree, cache and JSON protocol; startup included; Torch allocator excluded; replay is not new neural inference',
  runs=runs,allocation_saving=1-runs['compact']['allocations']/runs['full']['allocations'],
  temporary_saving=1-runs['compact']['temporary_allocations']/runs['full']['temporary_allocations'])
 (D/'HEAP90.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 print(json.dumps(z,indent=2,sort_keys=True))
if __name__=='__main__':main()
