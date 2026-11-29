import unittest
from policy78 import robust_gain,cell,select,fit
class TestPolicy(unittest.TestCase):
 def test_regret(self):
  self.assertEqual(robust_gain([.2,.5],[.2,.5]),0)
  self.assertAlmostEqual(robust_gain([.5,.1],[.2,.2]),-.1)
 def test_cells(self):
  self.assertEqual(cell({'JSD':.5,'SUSC':.4}),2)
  self.assertEqual(cell({'JSD':.49,'SUSC':.5}),1)
 def test_no_buy(self):
  m={'C0':[0.,0.],'A':[0.,0.],'B':[.2,5.]}
  self.assertEqual(select(m,.04),'C0')
  self.assertEqual(select(m,.03),'B')
 def test_shrink(self):
  r=[{'bin':0,'arms':{'C0':{'gain':0,'extra':0},'A':{'gain':1,'extra':2}}},{'bin':1,'arms':{'C0':{'gain':0,'extra':0},'A':{'gain':-1,'extra':4}}}]
  global_,bins=fit(r,['C0','A'],8)
  self.assertEqual(global_['A'],[0.,3.])
  self.assertAlmostEqual(bins[0]['A'][0],1/9)
  self.assertEqual(bins[3]['A'],global_['A'])
if __name__=='__main__':unittest.main()
