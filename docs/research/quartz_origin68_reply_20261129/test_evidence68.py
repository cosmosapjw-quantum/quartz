import unittest
from evidence68 import pattern,choose_reply,choose
class T(unittest.TestCase):
    def test_windows_and_fork(self):
        # root row 0, stones at 1 and 2; placing at 3 creates winning cells 0 and 4.
        a=(1<<1)|(1<<2)
        self.assertEqual(pattern(a,0)['wins'],[])
        self.assertEqual(pattern(a,0)['pairs'],[[0,3],[3,4]])
        self.assertEqual(pattern(a,0)['forks'],[3])
        self.assertEqual(pattern(a|1<<3,0)['wins'],[0,4])
    def test_reply_override(self):
        self.assertEqual(choose_reply([0,4,7],[.1,.2,.7],[4],[]),(4,'WIN'))
        self.assertEqual(choose_reply([0,4,7],[.1,.2,.7],[],[0]),(0,'BLOCK'))
        self.assertEqual(choose_reply([0,4,7],[.1,.2,.7],[],[0,4]),(7,'PRIOR'))
    def test_signed(self):
        self.assertEqual(choose(3,4,.9,[.4,.1,.1,.4]),3)
        self.assertEqual(choose(3,4,.01,[.2,.1,.2,.5]),4)
        self.assertEqual(choose(3,4,.0,[.2,.1,.2,.5]),3)
if __name__=='__main__':unittest.main()
