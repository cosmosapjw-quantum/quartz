from test_native100 import *
setup()
if sys.argv[1]=='generic':
 j=json.loads((D/'MULTIPLAN99.json').read_text())['lanes']['hex_rollout']['jobs'][0]
 with multi98.Quartz('hex_rollout',OLD/'quartz_multigame_resident99') as q:
  r=multi(q,j,dict(delta=.5,guard=True,audit=True))
  assert 'resident100' in r,'Origin99 generic ignores unknown resident100: required receipt absent'
else:
 with gzip.open(OLD/'RAPDEV99_0.jsonl.gz','rt') as f:x=json.loads(next(f))
 req=dict(x['arms']['1']['request']);req.pop('target99');req['resident100']=dict(delta=.5,guard=True,audit=True)
 with live95.safe.Server(OLD/'mcts_native99') as s:
  r=s.request(req);assert 'error' not in r,r
  assert 'resident100' in r
