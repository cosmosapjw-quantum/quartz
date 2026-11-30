"""Focused mathematical/semantic fixtures; --legacy-red runs actual old behavior."""
import sys,unittest
from paths94 import *
import numpy as np
LEGACY='--legacy-red' in sys.argv
if LEGACY:sys.argv.remove('--legacy-red')
from policy94 import compile94,effective_tokens,net_score,binary_witness
class FRGContract(unittest.TestCase):
    def test_covariance_cross_term(self):
        # Perfect correlated uncertain means F=100 D: net mean uncertainty zero.
        if LEGACY:
            from policy91 import empty,add,distribution
            g=empty();add(g,-1,-100,1);add(g,1,100,1)
            got=distribution(g,g)['var'] # old RISK's actual payoff-only variance
        else:got=net_score([.1,0],[[1,100],[100,10000]],'NET_LCB')['variance']
        self.assertAlmostEqual(got,0.,places=12)
    def test_compiled_shadowed_gene(self):
        genes=['FISH','CORE','LOCAL']
        got=set(genes) if LEGACY else set(effective_tokens(compile94(genes)))
        self.assertEqual(got,{'CORE','MEAN','LOCAL'})
    @unittest.skipIf(LEGACY,'new common-witness behavior')
    def test_common_witness(self):
        # Neither cell is individually worst-case positive. Together guaranteed .1.
        z=binary_witness([[.2,-.1],[-.1,.2]])
        self.assertEqual(z['bits'],[1,1]);self.assertAlmostEqual(z['objective'],.1)
        self.assertEqual(binary_witness([[-1,0],[-2,0]])['mask'],0)
    @unittest.skipIf(LEGACY,'new risk behavior')
    def test_joint_diagonal_entropy(self):
        c=[[1,100],[100,10000]]
        j=net_score([.1,0],c,'NET_LCB');d=net_score([.1,0],c,'DIAG_LCB');e=net_score([.1,0],c,'ENTROPIC')
        self.assertGreater(j['gain'],0);self.assertLess(d['gain'],0);self.assertAlmostEqual(e['gain'],.1)
        with self.assertRaises(ValueError):net_score([0,0],[[1,2],[2,1]],'MEAN')
    @unittest.skipIf(LEGACY,'new decoder behavior')
    def test_readout_disabled(self):
        from policy94 import readout
        z=dict(k=1,prev=2,base=3,after=True)
        self.assertEqual(readout('M',None,{},101,z,True,3),(3,None))
        z['prev']=3;self.assertEqual(readout('M',None,{},101,z,False,3),(3,None))
    @unittest.skipIf(LEGACY,'global stage-context witness')
    def test_cross_stage_cells_and_family_mass(self):
        from policy94 import cell
        from fit94 import weighted
        sp=compile94(['CORE','WITNESS','TRANSFER'])
        x=[0.]*20;x[1]=.5;c1=cell(x,sp);x[1]=1.;c2=cell(x,sp)
        self.assertEqual((c1,c2),(0,4))
        A=np.zeros((2,8));A[:,c1]=[.2,-.1];A[:,c2]=[-.1,.2]
        m=binary_witness(A);self.assertEqual(m['mask'],(1<<c1)+(1<<c2));self.assertAlmostEqual(m['objective'],.1)
        rows=[dict(stage=k,family='f',source='P92/'+str(k),prior=True) for k in (1,2)]
        self.assertAlmostEqual(sum(w for r,w in weighted(rows,sp,None)),.5)
if __name__=='__main__':unittest.main()
