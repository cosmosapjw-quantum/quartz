import unittest,numpy as np
from entropic73 import ATOMS,U,compatible,couple,posterior,make_kernel,quad
class Test(unittest.TestCase):
 def test_support(self):
  a=np.full(9,.1/8);b=a.copy();a[0]=.9;b[8]=.9
  self.assertFalse(compatible(a,b))
  ref=np.ones(61)/61;a=b=np.ones(9)/9
  p,z=couple(a,b,ref);self.assertIsNotNone(p)
  self.assertLess(np.max(abs(np.bincount(np.array(ATOMS)[:,0]+4,weights=p,minlength=9)-a)),1e-12)
  self.assertLess(np.max(abs(np.bincount(np.array(ATOMS)[:,1]+4,weights=p,minlength=9)-b)),1e-12)
 def test_identity(self):
  p=np.ones(61)/61
  mu=np.column_stack((U[:,1],U[:,2]));S=np.array([[.7,.12],[.12,.3]])
  z=np.array([.2,-.1]);a,_=posterior(p,z,mu,S)
  A=np.array([[.5,.5],[.5,-.5]]);shift=np.array([2.,-3.])
  b,_=posterior(p,A@(z-shift),(mu-shift)@A.T,A@S@A.T)
  self.assertTrue(np.allclose(a,b,rtol=0,atol=1e-14))
 def test_quadrature(self):
  p=np.ones(61)/61;mu=np.zeros((61,2));S=np.eye(2)
  s=quad(p,make_kernel(mu,S,9),0)
  self.assertLess(s['evsi'],1e-13);self.assertLess(s['martingale'],1e-13)
if __name__=='__main__':unittest.main()
