import unittest,numpy as np
from kg85 import posterior_update
class Test(unittest.TestCase):
 def test_rank_one_reduction(self):
  rng=np.random.default_rng(85)
  for n in (2,4,7):
   for m in (1,3,8):
    for _ in range(30):
     A=rng.normal(size=(n,n));K=A@A.T;mu=rng.normal(size=n);h=rng.normal(size=m);B=rng.normal(size=(m,m));R=B@B.T+.01*np.eye(m);i=n-1
     H=np.zeros((m,n));H[:,i]=h;y=rng.normal(size=m);b=rng.normal(size=m);v=np.linalg.solve(R,h);j=h@v
     expected=mu+K@H.T@np.linalg.solve(H@K@H.T+R,y-b-H@mu)
     got=posterior_update(mu,K,i,dict(J=j,v=v,b=[b.tolist()]),[1.],y)
     np.testing.assert_allclose(got,expected,rtol=1e-10,atol=1e-10)
     expectedK=K-K@H.T@np.linalg.solve(H@K@H.T+R,H@K)
     gotK=K-np.outer(K[:,i],K[:,i])*j/(1+j*K[i,i]);np.testing.assert_allclose(gotK,expectedK,rtol=1e-10,atol=1e-10)
 def test_duplicate_channel(self):
  h=np.array([1.,1.]);R=np.array([[1.,1.],[1.,1.01]])
  self.assertAlmostEqual(float(h@np.linalg.solve(R,h)),1.)
 def test_no_info(self):
  mu=np.array([0.,1.]);K=np.eye(2)
  np.testing.assert_array_equal(posterior_update(mu,K,1,dict(J=0.,v=[0.],b=[[0.]]),[1.],[2.]),mu)
if __name__=='__main__':unittest.main()
