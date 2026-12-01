"""Actual server proof-bypass API checks, no evaluator call needed."""
from paths107 import *
import subprocess,unittest
OLD=ROOT.parent/"quartz_origin105_reply_run_20261201/mcts_native105"
NEW=RUN/"mcts_native107"
H=[0,7,1,8,2,15]
def query(p,cap,flag=True,quartz=False):
 q=dict(cmd="research_gomoku7_k47",history=H,cap=cap,quartz=quartz,cache=True,history_encoding=True)
 if flag:q["nominee107"]=True
 s=subprocess.Popen([str(p),"--server"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 try:
  s.stdin.write(json.dumps(q)+"\n");s.stdin.flush()
  r=json.loads(s.stdout.readline())
  return r
 finally:s.terminate();s.communicate(timeout=10)
class Protocol(unittest.TestCase):
 def test_opt_in(self):
  p=Path(sys.argv[1])
  for cap in (8,32,64):
   r=query(p,cap)
   self.assertEqual(r.get("move"),3,r)
   self.assertEqual(r.get("physical_nn"),0)
   self.assertEqual(r.get("cap"),cap)
 def test_legacy(self):
  p=Path(sys.argv[1]);self.assertEqual(query(p,32,False)["move"],3)
  self.assertIn("error",query(p,8,False))
 def test_invalid(self):
  p=Path(sys.argv[1]);self.assertIn("error",query(p,0))
  self.assertIn("error",query(p,8,True,True))
if __name__=="__main__":unittest.main(argv=[sys.argv[0]],verbosity=2)
