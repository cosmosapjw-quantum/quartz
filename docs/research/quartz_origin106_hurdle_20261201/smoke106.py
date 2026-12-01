from paths106 import *
import runtime106 as rt,live95 as old
import collections as C
def main():
    _,m,_=old.load();ctx=old.nn_setup();models=rt.models();jobs=read(D/"NNPLAN106.json")["dev"];rows=[]
    for seed in (41,101,211):
        with rt.Native(old.load_eval(seed)) as s:
            for j in [x for x in jobs if x["seed"]==seed][:2]:
                h=j["history"];rr=[rt.move(s,h,a,seed,ctx,m,models) for a in rt.ARMS]
                b=rr[0];assert all(r["calls"]==b["calls"] and r["receipt"]["move"]==b["move"] and r["receipt"]["cache_receipt"]==b["receipt"]["cache_receipt"] for r in rr)
                for r in rr:
                    assert r["move"] not in h
                    if not r["controller106"]["eligible"]:assert r["move"]==b["move"]
                rows.append(dict(seed=seed,history=h,arms=[dict(arm=r["arm"],parent=r["receipt"]["move"],chosen=r["move"],calls=r["calls"],eligible=r["controller106"]["eligible"]) for r in rr]))
            assert s.ev.rows==s.checked
    write(D/"NN_SMOKE106.json",dict(roots=len(rows),queries=3*len(rows),calls=sum(r["calls"] for row in rows for r in row["arms"]),rows=rows,scope="Existing development roots, exact parent call/cache parity."))
    print("SMOKE106",len(rows),flush=True)
if __name__=="__main__":main()
