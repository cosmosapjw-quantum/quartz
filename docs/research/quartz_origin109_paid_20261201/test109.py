import unittest,random,math
from paid109 import *
class Tests(unittest.TestCase):
    def test_machine_endpoints(self):
        rng=random.Random(109)
        for _ in range(20000):
            n=rng.randrange(65);w=sum(rng.uniform(-1,1) for _ in range(n))
            d=rng.choice([0.,.5,1.,rng.random()]);lo,hi=intervals(n,w,d)
            a,b=(rng.uniform(-1,1) for _ in range(2))
            s=(w+a)+b
            v=(s-w)/2 if d==0 else s/(n+2) if d==1 else (d*w+(s-w))/(d*n+2)
            v=max(-1.,min(1.,v))
            self.assertLessEqual(lo,v);self.assertLessEqual(v,hi)
    def test_hurdle(self):
        def r(f,changed,Y,local,tail):
            return dict(family=f,changed=changed,Y=Y,local=local,tail=tail,features={"global_":0})
        cfg=dict(feature="global",risk="mean",shrink=4)
        rows=[r("A",True,0,-4,100),r("B",False,0,-2,0)]
        x=atoms(rows,cfg,0)
        self.assertAlmostEqual(x["mean"],(.96-.02)/6)
        self.assertTrue(x["buy"])
        self.assertAlmostEqual(x["pchange"],1/6)
        self.assertAlmostEqual(x["conditional"],1.)
        self.assertEqual(mask([],cfg),0)
    def test_certificate_and_tie(self):
        self.assertEqual(cert(((0,0),(0,0)),.5),(None,"uncertain"))
        self.assertEqual(cert(((32,32),(32,-32)),.5),(0,"legacy_guard"))
        self.assertEqual(cert(((32,-32),(32,32)),.5),(1,"exact"))
    def test_feature_cells(self):
        self.assertEqual(features(((6,0),(1,1)),20)["joint"],3)
        self.assertEqual(features(((1,0),(1,0)),20)["entropy"],1)
        self.assertEqual(features(((0,0),(0,0)),20)["qsign"],0)
if __name__=="__main__":unittest.main()
