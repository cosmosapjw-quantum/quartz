import unittest
from policy79 import reply_index,cell,contrast,fit,select
class Tests(unittest.TestCase):
 def test_reply(self):
  n=[0]*43
  for i in range(384):n[reply_index(n)]+=1
  self.assertEqual(min(n),384//43);self.assertLessEqual(max(n)-min(n),1)
 def test_contrast(self):
  self.assertAlmostEqual(contrast([.4,.2],[.3,.3]),-.1)
  self.assertEqual(cell({'JSD':.5,'SUSC':.1}),2)
 def test_hurdle(self):
  rows=[dict(bin=0,arms={'C0':dict(changed=False,gain=0,extra=0),'A':dict(changed=True,gain=.6,extra=2)}),dict(bin=1,arms={'C0':dict(changed=False,gain=0,extra=0),'A':dict(changed=False,gain=0,extra=2)})]
  z=fit(rows,['C0','A'])
  self.assertAlmostEqual(z['GLOBAL'][0]['A'][0],.3)
  self.assertEqual(z['DIRECT'][0]['A'][0],z['FACTOR'][0]['A'][0])
  rows.append(dict(bin=1,arms={'C0':dict(changed=False,gain=0,extra=0),'A':dict(changed=True,gain=.2,extra=2)}))
  z=fit(rows,['C0','A'])
  self.assertAlmostEqual(z['GLOBAL'][0]['A'][0],.8/3)
  self.assertNotAlmostEqual(z['DIRECT'][0]['A'][0],z['FACTOR'][0]['A'][0])
  for t in z.values():
   for q in t:self.assertEqual(select(q,1),'C0')
 def test_empty(self):
  z=fit([dict(bin=0,arms={'C0':dict(changed=False,gain=0,extra=0)})],['C0'])
  self.assertEqual(z['FACTOR'][3]['C0'],[0,0])
if __name__=='__main__':unittest.main()
