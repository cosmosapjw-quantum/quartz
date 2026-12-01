from paths108 import *
import runtime108_fixed as rt,statistics as st,random
def main(lane):
 models=read(D/"MODELS108.json")
 if lane=="rapfi":j=dict(read(P107/"RAPFIPLAN107.json")["jobs"][0],lane=lane)
 else:j=read(P107/"MULTIPLAN107.json")["lanes"][lane]["jobs"][0]
 out=[]
 with rt.Session(lane,"timing/"+lane) as s:
  h=s.opening(j)
  for rep in range(3):
   a=["SEQ","SKIP","CTG"];random.Random(10801+rep).shuffle(a)
   for arm in a:
    z=s.move(h,j,arm,models=models);out.append(dict(arm=arm,rep=rep,move=z["move"],calls=z["calls"],cpu_ns=z["cpu_ns"],wall_ns=z["wall_ns"],controller_cpu_ns=z["controller_cpu_ns"],chosen=z["chosen"]))
 write(RUN/f"TIMING108_{lane}.json",out)
 used=[r for r in out if r["rep"]];summ={}
 for a in ("SEQ","SKIP","CTG"):
  rr=[r for r in used if r["arm"]==a]
  summ[a]=dict(calls=st.mean(r["calls"] for r in rr),median_cpu_ms=st.median(r["cpu_ns"] for r in rr)/1e6,median_wall_ms=st.median(r["wall_ns"] for r in rr)/1e6,median_controller_ms=st.median(r["controller_cpu_ns"] for r in rr)/1e6,moves=[r["move"] for r in rr])
 write(D/f"TIMING108_{lane}.json",dict(queries=len(out),measured=len(used),summary=summ,raw_sha=sha(RUN/f"TIMING108_{lane}.json"),scope="Single historical root, two repetitions after warmup, shared host; no speed guarantee."))
 print(lane,summ,flush=True)
if __name__=="__main__":main(sys.argv[1])
