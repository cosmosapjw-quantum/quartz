from policy92 import choose,run_path,diff,geom_stop,N
def test():
 z=[0.]*N
 g=dict(spec=dict(init='TEACHER',retain=True),buy=[[0.]*N for _ in range(3)],retain=[[0.]*N for _ in range(3)])
 g['retain'][1][0]=.5;g['buy'][1][0]=.2
 x=[1.]+z[1:]
 assert choose(g,0,10,None,False,False,.1,x)[:3]==(True,10,True)
 # paid first stage, learn stop retained instead of paying for stage2
 assert choose(g,1,11,10,True,True,0.,x)[:3]==(False,10,True)
 # more valuable probe overrides retention
 g['buy'][1][0]=.6
 assert choose(g,1,11,10,True,False,0.,x)[:3]==(True,11,True)
 assert choose(g,4,12,11,True,False,0.,[])[:3]==(False,12,True)
 # sunk cost: same action with more physical work still has signed cost
 r=dict(rd={'0':dict(nn=1),'1':dict(nn=2)},labels={'GEOM':{'10':[1,4],'11':[1,0]}})
 assert diff(r,0,10,1,10,'GEOM')==[0,1]
 assert diff(r,0,10,1,11,'GEOM')==[0,-3]
 print('SEQUENTIAL state, retention, future cost, stage4 PASS')
if __name__=='__main__':test()
