"""Protocol guard regression; actual same-checkpoint parity is separate."""
from paths91 import T
import subprocess,json,sys
bin=sys.argv[1] if len(sys.argv)>1 else str(T/'mcts_demo')
q=dict(cmd='research_gomoku7_origin76',history=[0,1,2,3],cap=16,quartz=True,cache=True,allocation=3,history_encoding=True,prefix87=True,geom89_seed=101,compact90=True,teacher91=True)
p=subprocess.Popen([bin,'--server'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
# Invalid teacher mode (without native seed): reject specifically before any evaluator request.
q.pop('geom89_seed');p.stdin.write(json.dumps(q)+'\n');p.stdin.flush()
r=json.loads(p.stdout.readline());p.stdin.write('{"cmd":"quit"}\n');p.stdin.flush();p.wait(timeout=10)
assert 'teacher91 requires' in str(r),r
print('teacher91 guard PASS',r)
