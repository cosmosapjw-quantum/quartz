import unittest,math,numpy as np
from pair86 import contrast_kg,contrast_update
from scipy.integrate import quad
class T(unittest.TestCase):
 def test_reduction(self):
  rng=np.random.default_rng(86)
  for n in (2,4,7):
   for m in (1,3,8):
    for _ in range(30):
     a=rng.normal(size=(n,n));K=a@a.T;mu=rng.normal(size=n);l=np.zeros(n);l[0]=-1;l[-1]=1;h=rng.normal(size=m);b=rng.normal(size=(m,m));R=b@b.T+.1*np.eye(m);y=rng.normal(size=m)
     H=np.outer(h,l);V=H@K@H.T+R
     x,Q=contrast_update(mu,K,l,h,R,y)
     np.testing.assert_allclose(x,mu+K@H.T@np.linalg.solve(V,y-H@mu),rtol=1e-10,atol=1e-10)
     np.testing.assert_allclose(Q,K-K@H.T@np.linalg.solve(V,H@K),rtol=1e-10,atol=1e-10)
 def test_kg(self):
  for m in (-1.,-.1,0.,.1,1.):
   for s in (.1,1.,3.):
    for j in (.01,.5,3.):
     d=s*math.sqrt(j/(1+j*s));a=quad(lambda z:max(0,m+d*z)*math.exp(-z*z/2)/math.sqrt(2*math.pi),-12,12,epsabs=1e-10)[0]-max(0,m)
     self.assertAlmostEqual(contrast_kg(m,s,j),a,places=7)
  self.assertEqual(contrast_kg(0,0,1),0);self.assertEqual(contrast_kg(0,1,0),0)
if __name__=='__main__':unittest.main()
