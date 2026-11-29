import unittest,numpy as np
from typed75 import category,summary,U
class Test(unittest.TestCase):
 def test_category(self):
  r={'resident75':{'op':7},'typed75':{'before':[[3,-1,1]],'after':[[3,-1,-1]],'frontier':{'replies':[[2,-1,-1]]}}}
  self.assertEqual(category(r),0)
  r['typed75']['after']=[[3,-1,1]]
  self.assertEqual(category(r),4)
  r['resident75']['op']=1;r['allocation65']={'steps':[[3,1.,True,5,5]]}
  self.assertEqual(category(r),2)
  r['allocation65']['steps']=[[3,1.,False,5,5]]
  self.assertEqual(category(r),4)
 def test_martingale(self):
  p=np.ones(61)/61;L=np.tile([.1,.2,.3,.1,.3],(61,1));z=summary(p,L,0)
  self.assertLess(z['evsi'],1e-13);self.assertLess(z['martingale'],1e-13)
  L=np.column_stack((.1+.6*(U[:,1]>0),.9-.6*(U[:,1]>0)))
  z=summary(p,L,0);self.assertGreater(z['evsi'],0);self.assertLess(z['martingale'],1e-13)
if __name__=='__main__':unittest.main()
