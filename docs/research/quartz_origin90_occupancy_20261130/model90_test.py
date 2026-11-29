"""Meaningful contract tests for signed joint rescue policy; no neural calls."""
from pathlib import Path
import math

def main():
    assert Path(__file__).with_name("policy90.py").exists(), "joint signed-support policy not implemented"
    import policy90 as p
    m,v=p.moments([2.,2.],[-1.,1.])
    assert m==0 and abs(v-.2)<1e-14
    assert abs(p.kl_lower([.5,.5],[-1.,1.],0.)[0])<1e-14
    assert p.kl_lower([.5,.5],[-1.,1.],10.)[0]==-1.
    lo,kl=p.kl_lower([.5,.5],[-1.,1.],.01)
    assert -.15<lo<-.13 and abs(kl-.01)<1e-10
    snap=dict(k=0,history=[0,1,2,3],safe=[10,11],edges=[[10,0,0.,.6],[11,0,0.,.4]],geometry=[[10,[0.]*6],[11,[0.]*6]],bounds=[[10,-1,1],[11,-1,1]],incumbent=10)
    def row(f,win):
        return dict(family=f,seed=101,history=snap['history'],stages={'0':snap},choices={'GEOM':{'k':0,'a':10,'nn':1},'NEXT':{'k':1,'a':11,'nn':2},'FULL':{'k':4,'a':11,'nn':5}},cont={'10':{q:{'payoff':-1,'own_nn':3} for q in ['GEOM','FULL_G','C0']},'11':{q:{'payoff':win,'own_nn':3} for q in ['GEOM','FULL_G','C0']}})
    spec={'mode':'NEXT','gate':'MEAN','cell':'JOINT','continuation':'GEOM'}
    r=row('a',1);assert p.delta(r,'NEXT')==(2,1)
    rsame=row('a',1);rsame['choices']['NEXT']['a']=10
    assert p.delta(rsame,'NEXT')==(0,1), 'same action extra search must retain negative utility'
    rneg=row('a',-1);rneg['cont']['11']['GEOM']['own_nn']=1
    assert p.delta(rneg,'NEXT')==(0,-1), 'future own cost is signed'
    model=p.fit_policy([r,row('b',-1)],spec)
    out=p.score(model,snap,101,10,spec)
    duplicate=p.score(p.fit_policy([r,r,r,r,row('b',-1)],spec),snap,101,10,spec)
    for k in ['gain','mean','uncertainty','payoff','cost']:
        assert abs(out[k]-duplicate[k])<1e-13, (k,out,duplicate)
    assert p.score(p.fit_policy([],spec),snap,101,10,spec)['gain']==0.
    support=model['gates']['0']['support']
    assert [-2,0] in support and [2,0] in support and [0,0] in support
    cats=p.fit_joint([{'x':[0,1,1,0,0,.1,.2,0],'delta':[2,1],'weight':100.}], 'JOINT')
    post=p.posterior(cats,[0,1,1,0,0,.1,.2,0],{'gate':'CANTELLI','alpha':.05})
    assert post['gain']>0 and post['mean']>post['gain']
    for cell in ['GLOBAL','GEO','INFO','JOINT','ADD','SHRINK']:
        mm=p.fit_policy([r,row('b',-1)],dict(spec,cell=cell))
        oo=p.score(mm,snap,101,10,dict(spec,cell=cell))
        assert all(math.isfinite(oo[k]) for k in ['gain','mean','uncertainty'])
        assert (oo['evsi'] is None)==(cell in ('ADD','SHRINK'))
    old=p.base
    try:
        p.base=lambda *args:(False,10)
        positive=p.fit_policy([dict(r,family=str(i)) for i in range(100)],spec)
        state={}
        assert p.callback(snap,101,spec,positive,None,None,None,state)[0:2]==(True,10)
        assert state['rescue']
        later=dict(snap,k=1)
        assert p.callback(later,101,spec,positive,None,None,None,state)[0] is False
    finally:p.base=old
    import copy
    from fit90 import fit_all
    from paths90 import D,read
    ga=read(D/'GA90.json')
    def example(f):
        v=copy.deepcopy(row(f,1));v['geometry']='central';v['collection_nn']=100
        for child in ga['children']:v['choices'][child['id']]=dict(v['choices']['NEXT'])
        return v
    fit=fit_all([example('train'+str(i)) for i in range(6)],[example('cal0'),example('cal1')],{'seeds':[101,41,211]},ga)
    assert len(fit['children'])==3 and len(fit['grammars'])==13 and len(fit['arena_arms'])<=14
    assert fit['selected']!='GEOM' and fit['cal'][fit['selected']]['net']>0
    for replay in fit['acquisition']['strategies'].values():assert replay['calls']<=replay['budget']
    print('MODEL90_TEST PASS: moments, KL, signed cost, neutral tails, family replication, zero-data, mixture cells, one override, OOF mutation/CAL fit, acquisition replay')
if __name__=='__main__':main()
