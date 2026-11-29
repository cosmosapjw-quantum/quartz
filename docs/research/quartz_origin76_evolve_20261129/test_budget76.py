import unittest
from budget76 import ranks,update,config,FEATURES
class Test(unittest.TestCase):
 def test_midrank(self):
  self.assertEqual(ranks({k:.5 for k in FEATURES},{k:[0.,.5,.5,1.] for k in FEATURES}),{k:.5 for k in FEATURES})
 def test_dual(self):
  c=config(['GAP','DUAL']);self.assertGreater(update(c,.5,12),.5);self.assertLess(update(c,.5,4),.5)
  self.assertEqual(update(c,.99,16),1.);self.assertEqual(update(c,.01,4),0.)
if __name__=='__main__':unittest.main()
