import unittest
import numpy as np
from policy83 import fit,predict,compile_genes,choose_action
class Tests(unittest.TestCase):
 def test_joint(self):
  # scalar intercept, four unit-weight observations, prior precision 2, nu0=5, Psi0=I
  r=[([1.],[x,x*16],1.) for x in (1.,1.,1.,1.)]
  m=fit(r,['CORE']);mu,S=predict(m,[1.])
  self.assertTrue(np.allclose(mu,[2/3,32/3]))
  self.assertGreater(S[0][1],0)
  self.assertTrue(np.all(np.linalg.eigvalsh(S)>=-1e-12))
 def test_grammar(self):
  z=compile_genes(['VISIT','INFO','PRIOR','LCB','PAID','FREE','SEED'])
  self.assertEqual(z,dict(pool='PRIOR',groups=['CORE','INFO','SEED'],gate='LCB',buy='FREE'))
 def test_readout(self):
  pre=dict(history=[1,2,3,4],safe=[0,5],edges=[[0,2,0.,.4],[5,2,1.,.6]],bounds=[[0,-1,1],[5,-1,1]],geometry=[[0,[0]*6],[5,[1]*6]])
  base=dict(anchor=0,features={k:.5 for k in ('JSD','SUSC','GAP','PREC')})
  from action83 import feature
  f=feature(pre,base,5,101,0)['CORE']
  m=fit([(f,[2.,-8.],1.)]*16,['CORE'])
  spec=compile_genes(['UNION','MEAN','FREE'])
  self.assertEqual(choose_action(m,pre,base,101,0,spec),5)
  m=fit([(f,[-2.,8.],1.)]*16,['CORE'])
  self.assertEqual(choose_action(m,pre,base,101,0,spec),0)
if __name__=='__main__':unittest.main()
