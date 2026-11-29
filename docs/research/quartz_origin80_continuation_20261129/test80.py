import unittest
from policy80 import payoff_contrast,cell,fit,select
def row(g,extra=2):
 return dict(bin=3,tact=1,arms={'C0':dict(gain=0,extra=0),'A':dict(gain=g,extra=extra)})
class Tests(unittest.TestCase):
 def test_payoff(self):
  self.assertEqual(payoff_contrast([1,-1],[-1,1]),([2,-2],0.))
  self.assertEqual(payoff_contrast([1,1],[-1,0]),([2,1],1.5))
  self.assertEqual(payoff_contrast([0,0],[0,0]),([0,0],0.))
 def test_cells(self):
  pre={'history':list(range(8)),'safe':[2,3,4],'edges':[[2,1,0.,.2],[3,2,0.,.4],[4,0,0.,.4]]}
  r={'JSD':.5,'SUSC':.1}
  self.assertEqual(cell(pre,r,'INFO'),2);self.assertEqual(cell(pre,r,'TACT'),3)
 def test_signed(self):
  xs=[row(2),row(-1),row(0)]
  z=fit(xs,['C0','A'])
  self.assertAlmostEqual(z['GLOBAL'][0]['A'][0],1/3)
  self.assertAlmostEqual(z['DIRECT'][3]['A'][0],1/3)
  self.assertAlmostEqual(z['TAIL'][3]['A'][0],1/3-.5/3)
  self.assertEqual(select(z['GLOBAL'][0],.2),'C0')
  self.assertEqual(select(z['GLOBAL'][0],0),'A')
 def test_abstain(self):
  z=fit([row(0)],['C0','A'])
  for tab in z.values():
   for x in tab:self.assertEqual(select(x,0),'C0')
if __name__=='__main__':unittest.main()
