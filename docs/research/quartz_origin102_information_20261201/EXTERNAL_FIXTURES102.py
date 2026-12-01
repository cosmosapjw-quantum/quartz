"""Exercise the released generic search endpoint on bounded, deterministic trees."""
from paths102 import *
import subprocess
import verify_external102 as verify
BIN=RUN/"quartz_multigame_resident102"
def run_case(name,mode,d):
    q=dict(cmd="search",h=[],n=4,cap=32,lock=True,proof="generic",post=False,seed=1741,
           resident100=dict(delta=d,guard=False,audit=True,completion102=mode))
    p=subprocess.Popen([str(BIN)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    calls=0;ids={}
    def send(x):p.stdin.write(json.dumps(x)+"\n");p.stdin.flush()
    try:
        send(q)
        while True:
            row=json.loads(p.stdout.readline());typ=row["type"]
            if typ=="result":break
            h=row["h"];rootmove=h[0] if h else None
            terminal=(name=="win" and h==[0]) or (name=="two_deep" and len(h)>=2)
            if typ=="state":
                legal=[] if terminal else [0] if h or name=="sole" else [0,1,2,3]
                send(dict(id=ids.setdefault(tuple(h),len(ids)+1),player=(-1)**len(h),legal=legal,
                     terminal=terminal,value=-1 if name=="win" and terminal else 0))
            else:
                calls+=1;assert typ=="eval"
                priors=[1.]+[0.]*(len(row["legal"])-1)
                rootvalue=(1 if rootmove==0 else -1) if name=="positive" else (-1 if rootmove==0 else 1) if name=="negative" else (-0.125 if rootmove==0 else 1) if name=="rival" else 0
                send(dict(prior=priors,value=rootvalue*((-1)**len(h))))
        assert row["calls"]==calls
        if name in ("win","sole"):assert calls==row["visits"]==0 and row["route"] in ("WIN1","SOLE")
        else:verify.verify_generic(row,q)
        send(dict(cmd="quit"));assert p.wait(3)==0
        return row
    finally:
        if p.poll() is None:p.kill();p.wait()

def main():
    evidence=[]
    for case in ("neutral","positive","negative","rival","two_deep","win","sole"):
        for delta in (0.,.5,1.):
            full,early=[run_case(case,m,delta) for m in ("full","early")]
            verify.compare(full,early,"move","calls")
            f=full.get("resident100",{})
            evidence.append(dict(case=case,delta=delta,route=early["route"],move=early["move"],old=f.get("old"),
                mid_intervals=f.get("mid_intervals"),certified_action=f.get("certified_action"),full_values=f.get("values"),
                incumbent=f.get("incumbent"),full_step_calls=f.get("step_calls"),order=early.get("resident100",{}).get("order"),saved=full["calls"]-early["calls"]))
    assert any(a["old"] and a["old"][1][0]==0 for a in evidence)
    assert any(a["full_values"] and a["full_values"][0]==a["full_values"][1] for a in evidence)
    assert any(a["route"]=="WIN1" for a in evidence) and any(a["route"]=="SOLE" for a in evidence)
    assert any(a["certified_action"] is not None and a["certified_action"]!=a["incumbent"] for a in evidence)
    assert any(a["certified_action"] is not None and a["certified_action"]==a["incumbent"] for a in evidence)
    assert any(a["case"]=="two_deep" and a["full_step_calls"][-2:]==[0,0] for a in evidence)
    invalid=[]
    for mode in ("bad",2,True,{}):
        q=dict(cmd="search",h=[],n=4,cap=32,lock=True,proof="generic",post=False,seed=1741,resident100=dict(delta=1,guard=True,completion102=mode))
        proc=subprocess.run([str(BIN)],input=json.dumps(q)+"\n",text=True,capture_output=True)
        assert proc.returncode!=0 and not proc.stdout
        invalid.append(dict(mode=mode,exit=proc.returncode))
    write(D/"EXTERNAL_FIXTURES102.json",dict(binary=sha(BIN),cases=evidence,invalid_new_modes=invalid,queries=2*len(evidence),status="PASS"))
    print("EXTERNAL_FIXTURES102",len(evidence),sum(bool(v["saved"]) for v in evidence),flush=True)

if __name__=="__main__":main()
