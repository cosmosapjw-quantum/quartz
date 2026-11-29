import unittest
from policy81 import moments,accept,evidence
class Tests(unittest.TestCase):
 def test_moments(self):
  m,v=moments([1,1,1,1,6])
  self.assertAlmostEqual(m,1);self.assertAlmostEqual(v,(3-1)/11)
 def test_gate(self):
  self.assertTrue(accept(2,.2,.001,2));self.assertFalse(accept(2,.2,.1,2))
  self.assertFalse(accept(0,1,0,0));self.assertFalse(accept(2,0,0,0))
 def test_evidence(self):
  r=dict(allocation65={'edges':[[0,3,-1.5,.4],[1,2,.8,.3],[2,0,0,.3]]},partial={'bounds':[[0,-1,1],[1,-1,1],[2,-1,1]]})
  c={'anchor':0};self.assertEqual(evidence(r,c,0),0);self.assertEqual(evidence(r,c,1),4);self.assertEqual(evidence(r,c,2),3)
 def test_zero(self):
  self.assertEqual(moments([0,0,1,0,0]),(0.,0.))
if __name__=='__main__':unittest.main()
