"""Origin101 verification of split purchase/readout discounts.

The frozen Origin100 verifier is retained. This module checks explicit
guard_delta receipts directly; omitted guard_delta keeps legacy semantics.
"""
from copy import deepcopy
import math
import sys
from pathlib import Path
P100=Path(__file__).resolve().parent.parent/'quartz_origin100_divergent_20261201'
sys.path.insert(0,str(P100))
def stat(root, action):
    edge = next((e for e in root["edges"] if e["move"] == action), None)
    return [0, 0.] if edge is None else [edge["n"], edge["w"]]

def delta(x):
    assert type(x) in (int,float) and math.isfinite(x) and 0<=x<=1
    return float(x)

def close(a,b):
    return math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-9

def pair(z,root,physical,played,expected_guard_delta=None):
    b,r=z['incumbent'],z['rival']
    assert b!=r
    d=delta(z['delta'])
    gd=d if expected_guard_delta is None else delta(expected_guard_delta)
    assert type(z['guard']) is bool and type(z['audit']) is bool
    assert type(z['skipped']) is bool
    if expected_guard_delta is None:
        assert 'guard_delta' not in z and 'guard_intervals' not in z
    else:
        assert delta(z['guard_delta'])==gd
    assert len(z['old'])==len(z['new'])==len(z['bounds'])==2
    assert z['old']==[stat(root,a) for a in (b,r)]
    for n,w in z['old']:
        assert type(n) is int and n>=0 and math.isfinite(w) and abs(w)<=n+1e-8
    assert all(len(x)==2 and all(math.isfinite(v) for v in x)
               and -1<=x[0]<=x[1]<=1 for x in z['bounds'])
    clip=lambda v,i:max(z['bounds'][i][0],min(z['bounds'][i][1],v))
    def ints(dd):
        return [[clip((dd*w-2)/(dd*n+2),i),clip((dd*w+2)/(dd*n+2),i)]
                for i,(n,w) in enumerate(z['old'])]
    ri,gi=ints(d),ints(gd)
    def check_intervals(actual,expected):
        assert len(actual)==2 and all(len(x)==2 for x in actual)
        assert all(close(v,w) for x,y in zip(actual,expected) for v,w in zip(x,y))
    check_intervals(z['intervals'],ri)
    if expected_guard_delta is not None:
        check_intervals(z['guard_intervals'],gi)
    skipped=z['guard'] and gi[0][0]-gi[1][1]>1e-10
    assert z['skipped']==skipped
    assert z['root_n_before']==root['root_n']
    assert z['root_n_after']==root['root_n']+(0 if skipped else 4)
    assert z['nn_before']==root['evaluator_calls']
    assert z['nn_after']==physical==root['evaluator_calls']+z['extra']
    assert type(z['extra']) is int and 0<=z['extra']<=4
    assert len(z['block_calls'])==2
    assert all(type(v) is int and 0<=v<=2 for v in z['block_calls'])
    assert sum(z['block_calls'])==z['extra']
    for (n,w),(nn,ww) in zip(z['old'],z['new']):
        assert type(nn) is int and nn==n+(0 if skipped else 2)
        assert math.isfinite(ww) and abs(ww-w)<=(0 if skipped else 2+1e-9)
    candidates=root['candidates']
    assert z['ranks']==[next(i for i,x in enumerate(candidates) if x[0]==a) for a in (b,r)]
    if skipped:
        assert z['new']==z['old'] and z['extra']==0 and z['block_calls']==[0,0]
        assert z['values']==[] and z['chosen']==b
    else:
        values=[clip(ww/nn if d==1 else ((ww-w)/2 if d==0 else
                  (d*w+(ww-w))/(d*n+2)),i)
                for i,((n,w),(nn,ww)) in enumerate(zip(z['old'],z['new']))]
        assert len(z['values'])==2 and all(close(v,w) for v,w in zip(values,z['values']))
        assert z['chosen']==(r if z['values'][1]>z['values'][0] else b)
    assert played==z['chosen']
    if z['audit']:
        aft=z['after']
        assert aft['root_n']==z['root_n_after'] and aft['evaluator_calls']==physical
        assert [stat(aft,a) for a in (b,r)]==z['new']
        assert aft['candidates']==root['candidates']
        for a,_ in candidates:
            if a not in (b,r):assert stat(root,a)==stat(aft,a)
    else:
        assert 'after' not in z

def verify_rap(a,q):
    """Verify successful Rapfi response for legacy or explicit guard_delta."""
    import verify100 as core
    import verify_api100 as api100
    normalized=deepcopy(q)
    opt=normalized['resident100']
    explicit='guard_delta' in opt and opt['guard_delta'] is not None
    gd=delta(opt.pop('guard_delta')) if explicit else None
    opt.pop('guard_delta',None)
    d,guard,audit,mask,cells=api100._options(normalized)
    assert isinstance(a,dict) and 'error' not in a
    z=a.get('resident100')
    if z is None:
        api100.verify_rap(a,normalized)
        return
    if not explicit:
        api100.verify_rap(a,normalized)
        return
    assert delta(z['guard_delta'])==gd
    cell=z['cell'];assert type(cell) is int and 0<=cell<4
    effective=d if cells is None else cells[cell]
    assert delta(z['delta'])==effective
    assert type(z['mask']) is int and z['mask']==mask
    assert type(z['guard']) is bool and z['guard']==guard
    assert type(z['audit']) is bool and z['audit']==audit
    assert z['played']==a['best']
    root=a['result']
    distance=core.old.safe.e.reach(root)
    expected_cell=int(root['candidates'][0][0]!=z['incumbent'])+2*int(distance is not None and distance<=8)
    assert cell==expected_cell
    bounds={x[0]:x[1:3] for x in a['partial']['bounds']}
    visits={e['move']:e['n'] for e in root['edges']}
    eligible=[c for c in root['candidates'] if c[0]!=z['incumbent']
              and bounds[c[0]][1]>-1 and bounds[c[0]][1]>bounds[z['incumbent']][0]]
    rival=max(eligible,key=lambda c:(visits.get(c[0],0),c[1],-c[0]))[0] if eligible else None
    assert z['rival']==rival
    core.old.safe.verify(dict(a,best=z['incumbent']),normalized)
    inactive=z.get('inactive',False);assert type(inactive) is bool
    if inactive:
        assert z['extra']==0 and z['played']==z['incumbent']
        assert a['physical_nn']==a['NN_calls']
        assert rival is None or not(mask & (1<<cell))
        assert 'after' not in z and 'guard_intervals' not in z
        return
    assert mask & (1<<cell) and rival is not None
    assert z['bounds']==[bounds[z['incumbent']],bounds[rival]]
    assert bounds[a['best']][1]>-1
    pair(z,root,a['physical_nn'],a['best'],gd)

def verify_generic(a,q):
    """Verify active generic resident100 pair; proof bypass handled by caller."""
    z=a['resident100'];opt=q['resident100']
    assert z['incumbent']==a['original']
    assert delta(z['delta'])==delta(opt['delta'])
    assert z['guard']==opt['guard'] and z['audit']==opt.get('audit',False)
    assert z['bounds']==[[-1.,1.],[-1.,1.]]
    root=a['root'];b=z['incumbent']
    rival=max((x for x in root['candidates'] if x[0]!=b),
              key=lambda x:(stat(root,x[0])[0],x[1],-x[0]))[0]
    assert z['rival']==rival
    gd=opt.get('guard_delta')
    pair(z,root,a['calls'],a['move'],gd)
