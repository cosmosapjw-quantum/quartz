import unittest,math
from ctg108 import predict,mask
CFG=dict(mode="cell",risk="mean",shrink=4)
def rows(y,k,t,c=0):
    return [dict(family=str(i),cell=c,progress=0,Y=y,local=k,tail=t) for i in range(3)]
class TestCTG(unittest.TestCase):
    def test_same_action_saving(self):
        z=predict(rows(0,-4,0),CFG,dict(cell=0,progress=0),.01)
        self.assertTrue(z["skip"]);self.assertAlmostEqual(z["mean"],.12/7)
    def test_tail_reversal(self):
        x=rows(0,-4,10);c=dict(cell=0,progress=0)
        self.assertFalse(predict(x,CFG,c,.01)["skip"])
        self.assertTrue(predict(x,CFG,c,.01,local=True)["skip"])
    def test_joint_covariance(self):
        x=rows(0,-4,4);z=predict(x,CFG,dict(cell=0,progress=0),.01)
        self.assertAlmostEqual(z["mean"],0);self.assertAlmostEqual(z["variance"],0)
    def test_support_and_mask(self):
        x=rows(0,-4,0)
        self.assertEqual(mask(x,CFG,0,.01),14)
        self.assertFalse(predict(x,CFG,dict(cell=3,progress=0),.01)["skip"])
        self.assertFalse(predict(x[:1],CFG,dict(cell=0,progress=0),.01)["skip"])
if __name__=="__main__":unittest.main(verbosity=2)
