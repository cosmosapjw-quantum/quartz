import unittest, numpy as np
from robust74 import posterior, make_kernel, summary, fit_epsilon, U
class Test(unittest.TestCase):
 def test_tail(self):
  p=np.ones(61)/61;mu=np.column_stack((U[:,1],U[:,2]));S=np.eye(2)*.0001;H=np.eye(2)*.25**2
  pm,ln,r=posterior(p,np.array([1e3,1e3]),mu,S,H,.05,'MIX')
  self.assertLess(r,1e-12);self.assertTrue(np.allclose(pm,p,atol=1e-12))
  pt,ln,r=posterior(p,np.array([1e8,-1e8]),mu,S,H,.05,'STUDENT')
  self.assertTrue(np.allclose(pt,p,atol=1e-7))
 def test_mixture(self):
  p=np.ones(61)/61;mu=np.column_stack((U[:,1],U[:,2]));S=np.eye(2)*.2;H=np.eye(2)*.5
  z=np.array([.7,.4]);g,_,_=posterior(p,z,mu,S,H,.1,'GAUSS');m,_,r=posterior(p,z,mu,S,H,.1,'MIX')
  self.assertTrue(np.allclose(m,r*g+(1-r)*p,atol=1e-13))
 def test_null(self):
  p=np.ones(61)/61;mu=np.zeros((61,2));S=np.eye(2);H=np.eye(2)*4
  k=make_kernel(mu,S,H,.1,'MIX',12);a=summary(p,k,0,False);b=summary(p,k,0,True)
  self.assertLess(a['evsi'],1e-12);self.assertLess(a['martingale'],1e-12);self.assertLessEqual(b['evsi'],a['evsi']+1e-12)
 def test_fit(self):
  lg=np.log([.8,.1,.8,.1]);lh=np.log([.1,.8,.1,.8]);w=np.ones(4)/4
  e,g=fit_epsilon(lg,lh,w,4);self.assertAlmostEqual(e,.5,places=13);self.assertLess(abs(g),1e-12)
if __name__=='__main__':unittest.main()
