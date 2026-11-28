import unittest,numpy as np
from joint72 import ATOMS,U,compress,summary,bins
class Test(unittest.TestCase):
 def test_support_compression(self):
  self.assertEqual(len(ATOMS),61);self.assertNotIn((4,-4),ATOMS)
  L=np.arange(1,550,dtype=float)[:61*9].reshape(61,9);L/=L.sum(1)[:,None]
  p=np.ones(61)/61;v=summary(p,L)['evsi']
  for kind,k in [('single',3),('diff',5),('common',5)]:
   M=compress(L,kind);self.assertEqual(M.shape,(61,k));self.assertTrue(np.allclose(M.sum(1),1));self.assertGreaterEqual(v+1e-12,summary(p,M)['evsi'])
 def test_cross_candidate(self):
  p=np.full(61,1e-12);p[ATOMS.index((0,4))]=.5;p[ATOMS.index((0,-4))]=.5;p/=p.sum()
  L=np.full((61,9),1/9);L[ATOMS.index((0,4))]=[.992]+[.001]*8;L[ATOMS.index((0,-4))]=[.001]*8+[.992]
  s=summary(p,L);self.assertGreater(s['evsi'],.49);self.assertGreater(s['after'][0][2],.99);self.assertEqual(s['after'][0][0],0.)
 def test_bins(self):
  self.assertEqual(bins([.9,-.9],[.8,-.8],'RES'),[1,1])
  self.assertEqual(bins([.9,-.9],[.8,-.8],'RAW'),[2,0])
if __name__=='__main__':unittest.main()
