import unittest
from policy82 import priced,posterior,prefix_move
class Test(unittest.TestCase):
 def test_sunk_cost(self):
  self.assertAlmostEqual(priced(0,-12,4,.01,True),.08)
  self.assertAlmostEqual(priced(0,-12,4,.01,False),-.04)
  self.assertAlmostEqual(priced(0,-2,0,.01,True),.02)
 def test_nig(self):
  m,v=posterior([(1,1.),(3,1.)],prior=0.,k0=2.)
  self.assertAlmostEqual(m,1.);self.assertAlmostEqual(v,4/8)
  m,v=posterior([],prior=.2,k0=2.);self.assertAlmostEqual(m,.2);self.assertAlmostEqual(v,.5)
 def test_prefix(self):
  p={'safe':[0,1,2],'edges':[[0,3,-1.5,.3],[1,1,.8,.1],[2,0,0,.6],[3,9,9.,.9]],'bounds':[[0,-1,1],[1,-1,.5],[2,-1,1],[3,-1,1]]}
  self.assertEqual(prefix_move(p,0,'P_Q'),1)
  self.assertEqual(prefix_move(p,0,'P_VOTE'),0)
  self.assertEqual(prefix_move(p,0,'P_PRIOR'),2)
  self.assertEqual(prefix_move(p,0,'P_CHALL'),1)
if __name__=='__main__':unittest.main()
