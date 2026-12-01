from paths108 import *
import random
def main():
 w=read(D/"MATHHARNESS108.json");b=w["bank"];genes=sorted(b);r=random.Random(1082026)
 p={g:49*b[g]/16384 for g in genes};n={g:1+int(p[g]) for g in genes}
 while sum(n.values())<64:
  g=max(genes,key=lambda g:(p[g]-(n[g]-1),g));n[g]+=1
 modes={"CORE":"global","FISH":"cell","INTERACTION":"joint","PREDCODING":"progress","PAID_ALL":"joint","INFO_PAIR":"cell","GUARD_REUSE":"cell"}
 risks={"MEAN":"mean","NET_LCB":"lcb","DIAG_LCB":"diag","ENTROPIC":"ce","HURDLE":"mean"}
 shrink={"SHORT":4,"ALL":8}
 def pick(x):return r.choices(list(x),weights=[b[k] for k in x])[0]
 draws=[];configs=set()
 for g in genes:
  for i in range(n[g]):
   if g=="SEQ_CERT":draws.append(dict(gene=g,role="retained exact certificate"));continue
   cfg=(modes[g if g in modes else pick(modes)],risks[g if g in risks else pick(risks)],shrink[g if g in shrink else pick(shrink)])
   configs.add(cfg);draws.append(dict(gene=g,mode=cfg[0],risk=cfg[1],shrink=cfg[2]))
 for m in ("global","cell","progress","joint"):configs.add((m,"mean",4))
 out=dict(source=sha(D/"MATHHARNESS108.json"),slots=n,draws=draws,configs=[dict(mode=m,risk=r,shrink=s) for m,r,s in sorted(configs)],scope="Real weighted mutation configurations; no attribution to individual genes.")
 write(D/"MUTATIONS108.json",out);print("mutations",len(draws),len(configs),flush=True)
if __name__=="__main__":main()
