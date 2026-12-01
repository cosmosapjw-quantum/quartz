"""Behavior contract: categorical support, candidate legality and real tie-safe stop."""
import unittest
import numpy as np
from data106 import candidate
from hurdle106 import Hurdle,score,CLASSES
class Test106(unittest.TestCase):
    def test_candidate(self):
        s=dict(bounds=[[0,-1,1],[1,-1,1],[2,-1,1],[3,-1,-1]],safe=[0,1,2,3],
               edges=[[0,0,0,.2],[1,0,0,.5],[2,0,0,.1],[3,0,0,.2]],
               geometry=[[0,[0]*8],[1,[0]*8],[2,[1,0,1,0,0,0,0,0]],[3,[2]*8]])
        self.assertEqual(candidate(s,0),[0,1,2])
        self.assertIsNone(candidate(s,3))
    def test_hurdle_exact_uniform(self):
        rows=[dict(family=str(i),X={"CORE":[0.]},W=y,K=k,O=None) for i,(y,k) in enumerate([(-2,4),(0,0),(2,-4)])]
        h=Hurdle(rows,dict(feature="CORE",risk="MEAN",T=1.,alpha=.25))
        r=h.predict({"CORE":[0.]})
        self.assertAlmostEqual(sum(r["p"]),1.)
        self.assertTrue(all(v>0 for v in r["p"]))
        self.assertAlmostEqual(r["mean"],0.,places=13)
        self.assertAlmostEqual(r["risk_score"],0.,places=13)
        self.assertEqual(score(r),0)
    def test_cost_factor(self):
        rows=[dict(family=str(i),X={"CORE":[0.]},W=0,K=-5,O=None) for i in range(20)]
        h=Hurdle(rows,dict(feature="CORE",risk="MEAN",T=1.,alpha=.25))
        r=h.predict({"CORE":[0.]})
        self.assertAlmostEqual(r["mean"],.05,places=12)
        self.assertEqual(score(r),1)
        self.assertGreater(r["p"][2],.9)
    def test_joint_inference_requires_observation(self):
        rows=[dict(family=str(i),X={"CORE":[0.]},W=0,K=0,O=[0.,0.]) for i in range(3)]
        h=Hurdle(rows,dict(feature="CORE",risk="MEAN",T=1.,alpha=.25),idx=[0,1])
        with self.assertRaises(ValueError):h.predict({"CORE":[0.]})
if __name__=="__main__":unittest.main()
