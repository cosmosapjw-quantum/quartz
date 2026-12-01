from paths107 import *
import random,math
def generate():
 w=read(D/"MATHHARNESS107.json");rng=random.Random(1072026);bank=w["bank"];genes=sorted(bank)
 # Every gene receives one slot, remaining 49 allocated by largest remainder.
 p={g:49*bank[g]/16384 for g in genes};n={g:1+int(p[g]) for g in genes}
 while sum(n.values())<64:
  g=max(genes,key=lambda g:(p[g]-(n[g]-1),g));n[g]+=1
 assert sum(n.values())==64
 caps={"SHORT":8,"CORE":8,"ALL":64,"PAID_ALL":32,"INFO_PAIR":8}
 gates={"HURDLE":"uncertain","FISH":"entropy","INTERACTION":"geometry","PREDCODING":"disagree","GUARD_REUSE":"geometry","NET_LCB":"uncertain","DIAG_LCB":"disagree","ENTROPIC":"entropy","MEAN":"all"}
 def choose(x):return rng.choices(list(x),weights=[bank[g] for g in x])[0]
 draws=[];phenos=set()
 for g in genes:
  for _ in range(n[g]):
   if g=="SEQ_CERT":draws.append(dict(gene=g,role="external exact sequence certificate"));continue
   cap=caps[g if g in caps else choose(caps)];gate=gates[g if g in gates else choose(gates)]
   # Defined exclusively from paid root features, no labels.
   c=(cap,gate);phenos.add(c);draws.append(dict(gene=g,cap=cap,gate=gate))
 for cap in (8,32,64):phenos.add((cap,"all"))
 write(D/"MUTATIONS107.json",dict(source=sha(D/"MATHHARNESS107.json"),slots=n,draws=draws,phenotypes=[dict(cap=c,gate=g) for c,g in sorted(phenos)],scope="Actual weighted proposal draws, not gene causal credit; development diagnostics only."))
 print("MUTATIONS107",len(draws),len(phenos),flush=True)
if __name__=="__main__":generate()
