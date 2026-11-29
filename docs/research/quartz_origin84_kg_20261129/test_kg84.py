import unittest,math,numpy as np
from kg84 import kg
from scipy.integrate import quad
class Test(unittest.TestCase):
 def test_exact(self):
  self.assertAlmostEqual(kg([0,0],[0,1]),1/math.sqrt(2*math.pi),places=12)
  self.assertEqual(kg([1,-2],[3,3]),0)
  self.assertEqual(kg([1,2],[0,0]),0)
 def test_numeric(self):
  rng=np.random.default_rng(84)
  for i in range(50):
   m=rng.normal(size=5);d=rng.normal(size=5)
   z=quad(lambda x:max(m+d*x)*math.exp(-x*x/2)/math.sqrt(2*math.pi),-10,10,epsabs=1e-8,limit=200)[0]-max(m)
   self.assertAlmostEqual(kg(m,d),z,places=6)
if __name__=='__main__':unittest.main()
