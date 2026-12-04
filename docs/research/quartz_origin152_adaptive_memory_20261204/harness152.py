"""Evidence-typed allocation for the adaptive-memory research cycle."""
import math
from common152 import *
PATH=D/"MATHHARNESS152.json"
def initialize():
 old=read(PD/"MATHHARNESS151.json")
 h={"schema":"quartz-mathharness152/v1","purpose":"bounded research proposal allocation; not a probability of strength superiority",
  "prior151":{"path":str(PD/"MATHHARNESS151.json"),"sha256":sha(PD/"MATHHARNESS151.json"),"candidates":old["candidates"],"legacy":old["legacy"],"context_decisions":old["context_decisions"]},
  "previous_results":{"path":str(PD/"RESULTS151.json"),"sha256":sha(PD/"RESULTS151.json")},
  "candidates":{},"evidence_ledger":{},"stage_history":[],
  "contracts":{"all_prior_candidates_retained":True,"new_strength_credit_once_per_semantic_context":True,
   "cost":"CPU/wall/physical evaluators/memory operations retained separately",
   "identity":"history/state/evaluator/schema/version distinct; stale empirical statistics never exact evidence",
   "stage_admission_is_performance":False}}
 write(PATH,h);return h
def update(stage,candidate,kind,artifact,score=0.):
 h=read(PATH)if PATH.exists()else initialize()
 assert kind in ("scope","literature","derived","numerically_checked","implementation_verified","empirical","review")
 p=Path(artifact);assert p.is_file();eid=stage+":"+sha(p)
 if eid in h["evidence_ledger"]:raise ValueError("duplicate stage evidence")
 c=h["candidates"].setdefault(candidate["id"],dict(candidate,log_priority=0.,first_stage=stage))
 score=max(-1.,min(1.,float(score)));c["log_priority"]=max(-4.,min(4.,c["log_priority"]+score))
 den=sum(math.exp(x["log_priority"])for x in h["candidates"].values());n=len(h["candidates"])
 for x in h["candidates"].values():x["proposal_weight"]=.8*math.exp(x["log_priority"])/den+.2/n
 h["evidence_ledger"][eid]={"candidate":c["id"],"kind":kind,"artifact":str(p),"sha256":sha(p),"priority_score":score,"performance_credit":kind=="empirical"}
 h["stage_history"].append({"stage":stage,"candidate":c["id"],"evidence":eid,"weights":{k:v["proposal_weight"]for k,v in h["candidates"].items()}})
 h["latest_stage"]=stage;write(PATH,h);write(D/"harness_snapshots"/(stage+".json"),h);return h
