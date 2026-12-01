"""Independent replay of stored sums, fixed-bound readout and acquisition receipts."""
from paths102 import *
import math
import verify_guard101 as legacy
from copy import deepcopy

def pair102(z,root,physical,played):
    b,r=z["incumbent"],z["rival"]
    assert b!=r and z["chosen"]==played
    old=z["old"];bounds=z["bounds"];d=z["delta"];gd=z.get("guard_delta",d)
    assert old==[legacy.stat(root,a) for a in (b,r)]
    assert z["ranks"]==[next(i for i,c in enumerate(root["candidates"]) if c[0]==a) for a in (b,r)]
    assert all(-1<=l<=u<=1 for l,u in bounds) and 0<=d<=1 and 0<=gd<=1
    clamp=lambda x,i:max(bounds[i][0],min(bounds[i][1],x))
    def initial(delta):
        return [[clamp((delta*w+k)/(delta*n+2),i) for k in (-2,2)] for i,(n,w) in enumerate(old)]
    def retained(i,zsum):
        n,w=old[i]
        v=zsum/(n+2) if d==1 else (zsum-w)/2 if d==0 else (d*w+(zsum-w))/(d*n+2)
        return clamp(v,i)
    assert initial(d)==z["intervals"]
    gu=initial(gd)
    if "guard_delta" in z:assert z["guard_intervals"]==gu
    skipped=z["guard"] and gu[0][0]-gu[1][1]>1e-10
    assert z["skipped"]==skipped
    n=z["forced_visits"]; steps=z["step_calls"]
    assert n==len(z["order"])==len(steps) and n in (0,2,4)
    assert z["order"]==([b,r]*2)[:n] and all(type(c) is int and c in (0,1) for c in steps)
    assert z["block_calls"]==[sum(steps[::2]),sum(steps[1::2])]
    assert sum(steps)==z["extra"]==physical-root["evaluator_calls"]
    assert z["nn_after"]==physical and z["nn_before"]==root["evaluator_calls"]
    assert z["root_n_before"]==root["root_n"] and z["root_n_after"]==root["root_n"]+n
    assert [a[0] for a in z["new"]]==[a[0]+n//2 for a in old]
    cert=None
    if skipped:
        assert n==0 and z["mid_stats"] is None and z["mid_intervals"] is None and z["new"]==old
    else:
        mid=z["mid_stats"]
        assert all(nn==no+1 and wo-1<=wm<=wo+1 for (no,wo),(nn,wm) in zip(old,mid))
        ints=[[retained(i,wm+k) for k in (-1,1)] for i,(nn,wm) in enumerate(mid)]
        assert ints==z["mid_intervals"]
        cert=b if ints[0][0]>=ints[1][1] else r if ints[1][0]>ints[0][1] else None
        if n==2:assert z["new"]==mid
        else:assert n==4 and all(wm-1<=wend<=wm+1 for (_,wm),(_,wend) in zip(mid,z["new"]))
    assert z["certified_action"]==cert
    early=not skipped and cert is not None and z["completion102"]=="early"
    assert z["early"]==early and n==(0 if skipped else 2 if early else 4)
    vals=[retained(i,wend) for i,(_,wend) in enumerate(z["new"])] if n==4 else []
    assert z["values"]==vals and played==(b if skipped else cert if early else r if vals[1]>vals[0] else b)
    if cert is not None:assert played==cert
    if z["audit"]:
        after=z["after"]
        assert after["root_n"]==root["root_n"]+n and after["evaluator_calls"]==physical
        assert after["candidates"]==root["candidates"] and z["nonpair_unchanged"] is True
        assert [legacy.stat(after,a) for a in (b,r)]==z["new"]
        assert all(legacy.stat(root,a)==legacy.stat(after,a) for a,_ in root["candidates"] if a not in (b,r))
    else:assert "after" not in z and z["nonpair_unchanged"] is None

def verify_generic(res,q):
    opt=q["resident100"]
    if "completion102" not in opt:return legacy.verify_generic(res,q)
    root=res["root"];z=res["resident100"];b=res["original"]
    assert b==z["incumbent"] and z["completion102"]==opt["completion102"]
    assert z["delta"]==opt["delta"] and z["guard"]==opt["guard"] and z["audit"]==opt.get("audit",False)
    assert z["bounds"]==[[-1.,1.],[-1.,1.]]
    assert z["rival"]==max((c for c in root["candidates"] if c[0]!=b),
                           key=lambda c:(legacy.stat(root,c[0])[0],c[1],-c[0]))[0]
    pair102(z,root,res["calls"],res["move"])

def verify_rap(res,q):
    opt=q["resident100"]
    if "completion102" not in opt:return legacy.verify_rap(res,q)
    from verify100 import old
    clean=deepcopy(q);del clean["resident100"]["completion102"]
    z=res.get("resident100")
    if z is None or z.get("inactive"):return legacy.verify_rap(res,clean)
    assert z["completion102"]==opt["completion102"]
    root=res["result"];b=z["incumbent"];r=z["rival"]
    old.safe.verify(dict(res,best=b),clean)
    distance=old.safe.e.reach(root)
    cell=int(root["candidates"][0][0]!=b)+2*int(distance is not None and distance<=8)
    assert cell==z["cell"] and z["mask"]==opt.get("mask",15) and (1<<cell)&z["mask"]
    assert z["delta"]==(opt["cell_deltas"][cell] if opt.get("cell_deltas") else opt["delta"])
    assert z["guard"]==opt["guard"] and z["audit"]==opt.get("audit",False)
    bounds={a:[l,u] for a,l,u,*_ in res["partial"]["bounds"]}
    targets=[c for c in root["candidates"] if c[0]!=b and bounds[c[0]][1]>max(-1,bounds[b][0])]
    assert r==max(targets,key=lambda c:(legacy.stat(root,c[0])[0],c[1],-c[0]))[0]
    assert z["bounds"]==[bounds[b],bounds[r]] and z["played"]==res["best"]
    pair102(z,root,res["physical_nn"],res["best"])

def compare(full,early,move,physical):
    assert full[move]==early[move]
    f,e=full.get("resident100"),early.get("resident100")
    assert (f is None)==(e is None)
    saved=full[physical]-early[physical]
    assert 0<=saved<=2
    if f is None or f.get("inactive"):
        assert f==e and saved==0
        return
    for key in ("incumbent","rival","old","bounds","skipped","mid_stats","mid_intervals","certified_action","chosen"):
        assert f[key]==e[key],key
    n=e["forced_visits"]
    assert e["order"]==f["order"][:n] and e["step_calls"]==f["step_calls"][:n]
    assert saved==sum(f["step_calls"][n:])
    if not e["early"]:assert f["new"]==e["new"] and f["values"]==e["values"]
