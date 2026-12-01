"""Actual native protocol negative fixtures; no training or strength credit."""
from paths103 import *
import native103,live95 as old
from copy import deepcopy
sm=next(x for x in read(RUN/"SMOKE103.json") if x["stop"].get("anchor103"))
q=sm["stop"]["request101"];seed=sm["seed"];h=sm["history"];expected=sm["stop"]["anchor103"]["pair"]
def request(s,req,choice=None,readout=None):
    start=s.ev.rows;phases=[]
    s.send(req)
    while True:
        r=s.read();t=r.get("type")
        if t=="k47_eval":s.evaluate(r,h)
        elif t=="readout101_mid":
            f=next(z for z in sm["stop"]["fallback101"] if z["k"]==r["k"])
            s.send(dict(cmd="readout101_choice",base=f["base"],go=f["go"],move=f["move"]))
        elif t=="anchor103_mid":
            assert r["pair"]==expected and choice is not None
            phases.append(t);s.send(choice)
        elif t=="anchor103_observed":
            assert readout is not None
            phases.append(t);s.send(readout)
        else:
            return dict(response=r,physical_calls=s.ev.rows-start,phases=phases)
def main():
    results=[]
    occupied=h[0]
    with native103.Native103(old.load_eval(seed)) as s:
        for k,v in (("readout101_audit",False),("readout101_id",1),("readout101_reference",True),("readout101_full_variance",True),("information102",{"max_visits":2})):
            p=deepcopy(q);p[k]=v;z=request(s,p)
            assert "error" in z["response"] and z["physical_calls"]==0
            results.append(dict(test="invalid_config:"+k,**z))
        for label,choice,readout,calls in (
            ("illegal_free_move",dict(cmd="anchor103_choice",buy=False,move=occupied),None,1),
            ("ambiguous_buy",dict(cmd="anchor103_choice",buy=True,move=expected[0]),None,1),
            ("unknown_choice_command",dict(cmd="bad",buy=False,move=expected[0]),None,1),
            ("illegal_postpurchase_move",dict(cmd="anchor103_choice",buy=True),dict(cmd="anchor103_readout",move=occupied),3),
            ("unknown_postpurchase_command",dict(cmd="anchor103_choice",buy=True),dict(cmd="bad",move=expected[0]),3)):
            z=request(s,q,choice,readout);assert "error" in z["response"] and z["physical_calls"]==calls,(label,z)
            results.append(dict(test=label,**z))
        # Each failure must leave the server able to process the next valid request.
        r=request(s,q,dict(cmd="anchor103_choice",buy=False,move=expected[0]));assert r["response"]["move"]==expected[0] and r["physical_calls"]==1
    out=dict(source=sha(Path(__file__)),binary=sha(native103.BIN),seed=seed,history=h,rejected=len(results),tests=results,valid_recovery=r,scope="Actual server callback errors, no new independent strength observations.")
    write(D/"NEGATIVE103.json",out)
    print("NEGATIVE103",len(results),"recovery move",r["response"]["move"],flush=True)
if __name__=="__main__":main()
