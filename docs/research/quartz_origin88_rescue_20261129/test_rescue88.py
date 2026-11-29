"""Analytic and causal feature contracts. RED before implementation."""
import unittest, numpy as np
from rescue88 import fit_cat,predict_cat,conditional,expanded,STAGES
class T(unittest.TestCase):
 def test_category_signed(self):
  # Known finite categorical posterior. Costs may be negative.
  z=[2,-1,0,-2,1];p=[.1,.2,.5,.1,.1];f=[-5,2,-10,3,1];s=[4]*5
  m=conditional(p,z,f,s,'CAT')
  self.assertAlmostEqual(m,sum(a*(b-.01*(c+d)) for a,b,c,d in zip(p,z,f,s)))
  self.assertAlmostEqual(conditional([1],[0],[-8],[4],'CAT'),.04)
  self.assertAlmostEqual(conditional([1],[-2],[0],[0],'DOWN'),0)
 def test_finite_model(self):
  rows=[([.01,0,0,0,0,0,0,0],(0,-8,4),.5),([.02,1,1,1,0,0,0,0],(2,3,4),.5)]
  m=fit_cat(rows,'JOINT');o=predict_cat(m,rows[0][0])
  self.assertAlmostEqual(sum(o['p']),1);self.assertTrue(np.isfinite(o['f']).all())
  self.assertGreaterEqual(min(o['p']),0)
 def test_fixed_support(self):
  s=dict(edges=[[i,0,0.,1/(i+2)] for i in range(12)],safe=list(range(12)),geometry=[[i,[i,0,0,11-i,0,0]] for i in range(12)],incumbent=0,bounds=[[i,-1,1] for i in range(12)])
  t=dict(s,edges=[[i,int(i==7),float(i==7),v] for i,n,w,v in s['edges']],incumbent=7)
  self.assertEqual(expanded(s,'FIXED'),expanded(t,'FIXED'))
  self.assertIn(7,expanded(t,'EXPAND'))
if __name__=='__main__':unittest.main()
