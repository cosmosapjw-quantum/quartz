import unittest,numpy as np
from channel71 import basis,likelihood,partition_diagnostic
class T(unittest.TestCase):
    def model(self):
        return dict(channel={'5':[[.2,.3,.5]]*25},center={'5':[0.]*33},channel_coef=[[0.]*136,[0.]*136,[0.]*136])
    def test_cut(self):
        m=self.model();x=[0.]*33;x[7]=.5;x[26]=.7
        m['channel_coef'][0][7-2]=1.;m['channel_coef'][1][10+26-12]=1.;m['channel_coef'][2][31]=1.
        p=likelihood(m,x,5,'COND');g=likelihood(m,x,5,'CUTG');s=likelihood(m,x,5,'CUTS')
        self.assertTrue(np.allclose(p.sum(1),1));self.assertGreater(np.max(abs(p-g)),.01);self.assertGreater(np.max(abs(p-s)),.01)
        self.assertTrue(np.allclose(likelihood(m,[0.]*33,5,'COND'),m['channel']['5']))
        q=np.full(25,1/25);a=partition_diagnostic(q,p,g);self.assertLess(abs(a['chain_residual']),1e-12);self.assertGreater(a['joint_kl'],0)
    def test_latent_and_coupling(self):
        x=[0.]*33;x[7]=.5;x[26]=.5
        h=basis(x,[0.]*33,'COND');self.assertEqual(h.shape,(25,136));self.assertAlmostEqual(h[24,31],.25);self.assertAlmostEqual(h[24,65],.25);self.assertAlmostEqual(h[0,65],-.25)
        self.assertEqual(basis(x,[0.]*33,'CUTG')[24,31],0)
if __name__=='__main__':unittest.main()
