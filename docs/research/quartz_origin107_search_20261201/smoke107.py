from paths107 import *
import runtime107 as rt,live95 as old
def main():
    rows=[];p=read(P106/"TACTICAL_AUDIT106.json")["result"]["rows"];ctx=old.nn_setup()
    for seed in (41,101,211):
        with rt.Native(old.load_eval(seed)) as s,rt.Native(old.load_eval(seed),bin=ROOT.parent/"quartz_origin105_reply_run_20261201/mcts_native105") as prior:
            for j in [x for x in p if x["seed"]==seed][:2]:
                h=j["history"];b=prior.search(h,False);a=s.nominate(h,32)
                semantic=("move","votes","visits","physical_nn","cache_receipt","cap","kind","proof")
                assert all(a[k]==b[k] for k in semantic)
                rr=[s.nominate(h,k) for k in (8,64)]
                assert all(z["actual_nn"]<=z["cap"]+1 and z["move"] not in h for z in rr)
                rows.append(dict(seed=seed,history=h,baseline={k:b[k] for k in semantic},nominees=[{k:z[k] for k in semantic} for z in [rr[0],a,rr[1]]]))
    assert len(rows)==6
    write(D/"NN_SMOKE107.json",dict(roots=len(rows),queries=4*len(rows),calls=sum(x["baseline"]["physical_nn"]+sum(r["physical_nn"] for r in x["nominees"]) for x in rows),rows=rows,scope="Existing dev roots, unflagged B32 vs new flagged B32 exact semantic parity; B8/B64 actual same NN."))
    print("NN_SMOKE107",len(rows),flush=True)
if __name__=="__main__":main()
