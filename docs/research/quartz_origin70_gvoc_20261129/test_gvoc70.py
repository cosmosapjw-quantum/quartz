import unittest,numpy as np,math
from gvoc70 import summary
class T(unittest.TestCase):
    def test_decision_information(self):
        p=np.full(25,1e-12);p[0]=p[24]=.5;p/=p.sum()
        L=np.full((25,3),1/3);L[0]=[.999,.0005,.0005];L[24]=[.0005,.0005,.999]
        s=summary(p,L);self.assertGreater(s['evsi'],.49);self.assertGreater(s['mi'],.68)
        self.assertAlmostEqual(s['g'],0,places=10)
    def test_irrelevant_information(self):
        p=np.full(25,1e-12);p[12]=p[24]=.5;p/=p.sum()
        L=np.full((25,3),1/3);L[12]=[.999,.0005,.0005];L[24]=[.0005,.0005,.999]
        s=summary(p,L);self.assertLess(s['evsi'],1e-9);self.assertGreater(s['mi'],.68)
    def test_robust_negative(self):
        p=np.full(25,1e-12);p[21]=p[9]=.5;p/=p.sum()
        L=np.full((25,3),1/3);L[21]=[.999,.0005,.0005];L[9]=[.0005,.0005,.999]
        s=summary(p,L);self.assertLess(s['rob_evsi'],-.24)
if __name__=='__main__':unittest.main()
