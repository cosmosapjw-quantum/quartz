from paths106 import *
import external106 as e
def generic():
    m=e.generic_setup();p=read(D/"MULTIPLAN106.json");old=read(P103/"MULTIPLAN103.json");rows={}
    for lane in e.GENERIC:
        j=dict(old["lanes"][lane]["jobs"][-1],delta=p["lanes"][lane]["jobs"][0]["delta"])
        scratch=RUN/"smoke"/lane;scratch.mkdir(parents=True,exist_ok=True);os.chdir(scratch)
        with m.Quartz(lane) as q:
            a=q.query(j["h"],j,"IFULL50",audit=True);b=q.query(j["h"],j,"SEQ50",audit=True)
            # Use exact independent verifier inherited in m.query and direct comparison.
            m.verification.compare(a,b,"move","calls")
            rows[lane]=dict(delta=j["delta"],full=a["calls"],early=b["calls"],same_move=a["move"]==b["move"],query_count=2)
    write(D/"GENERIC_SMOKE106.json",rows);print("GENERIC_SMOKE106",rows,flush=True)
def rapfi():
    import rapfi103 as r
    p=read(D/"RAPFIPLAN106.json");old=read(P103/"RAPFIPLAN103.json");j=old["jobs"][0];delta=p["jobs"][0]["delta"]
    r.WORK=RUN/"smoke"/"rapfi";r.WORK.mkdir(parents=True,exist_ok=True)
    with r.Server() as s:
        a=r.move(s,j["opening"],j,"IFULL50",audit=True,delta=delta);b=r.move(s,j["opening"],j,"SEQ50",audit=True,delta=delta)
        r.verify.compare(a["receipt"],b["receipt"],"best","physical_nn")
    write(D/"RAPFI_SMOKE106.json",dict(delta=delta,full=a["calls"],early=b["calls"],same_move=a["move"]==b["move"],query_count=2));print("RAPFI_SMOKE106",read(D/"RAPFI_SMOKE106.json"),flush=True)
if __name__=="__main__":{"generic":generic,"rapfi":rapfi}[sys.argv[1]]()
