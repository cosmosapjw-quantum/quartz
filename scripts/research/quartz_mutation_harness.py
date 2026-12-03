"""QUARTZ research-local evidence-aware mutation/weight ledger v2.

Historical masses are proposal priors, not calibrated probabilities. New
performance credit is one per candidate/regime/opening family, with paired
score and resource vectors. Diagnostics, fits and exact checks never masquerade
as independent arena evidence. No automatic production promotion.
"""
import hashlib,json,math
from collections import defaultdict
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def generate(w):
 p=w["seq131_proposal"]["masses"]
 # Inherit mechanisms rather than discarding failed full policies.
 return {
 "M":dict(mode=6,parents=["131:M","130:Q"],mechanisms=["exact_memory","decision_certificate"],prior=p["M"],role="anchor"),
 "S":dict(mode=11,parents=["131:M","127:typed_identity"],mechanisms=["exact_memory","D4_rule_orbit","decision_certificate"],prior=p["M"],role="memory"),
 "G":dict(mode=12,parents=["131:R","121:calibration","120:obligation","124:incremental"],mechanisms=["D4_rule_orbit","joint_success_cost","one_step_STOP","partial_meet"],prior=(p["M"]+p["R"])/2,role="acquisition"),
 "T":dict(mode=13,parents=["132:G","110:KG2","123:conditional_second","109:paid"],mechanisms=["D4_rule_orbit","joint_success_cost","conditional_second","partial_meet"],prior=(p["M"]+p["R"])/2,role="acquisition"),
 "F":dict(mode=14,parents=["131:V","131:R"],mechanisms=["D4_rule_orbit","forced_two_rank","partial_meet"],prior=(p["V"]+p["R"])/2,role="mechanism_control")}
def delta(a,b):
 assert a>=0 and b>=0 and math.isfinite(a) and math.isfinite(b)
 return (b-a)/max(a,b,1e-12)
def record(w,stage,role,regime,source,rows=(),diagnostic=None):
 assert role in ("contract","derived","verification","train","calibration","arena","timing","review","closeout")
 assert len(source)==64 and all(c in "0123456789abcdef" for c in source)
 rows=sorted([dict(r) for r in rows],key=lambda r:(r["candidate"],r["family"]))
 core=dict(role=role,regime=regime,rows=rows,diagnostic=diagnostic)
 key=digest(core)
 ledger=w.setdefault("mutation_harness_v2",dict(version=2,events=[],credited={},candidates=generate(w)))
 if any(e["semantic_id"]==key for e in ledger["events"]):return False
 masses=w["seq132_proposal"]["masses"];prior=masses.copy();groups=defaultdict(list);pending={}
 if role!="arena":assert not rows
 for r in rows:
  c=r["candidate"];assert c in masses and r["baseline"] in masses and c!=r["baseline"]
  assert 0<=r["score"]<=1 and r["candidate_moves"]>0 and r["baseline_moves"]>0
  tag=digest([regime,c,r["family"]])
  sig=digest(r)
  assert tag not in pending,"duplicate candidate/family in receipt"
  if tag in ledger["credited"]:
   assert ledger["credited"][tag]==sig,"conflicting or alternative comparison of credited family"
   continue
  pending[tag]=sig
  nn=delta(r["candidate_nn"]/r["candidate_moves"],r["baseline_nn"]/r["baseline_moves"])
  cpu=delta(r["candidate_cpu"]/r["candidate_moves"],r["baseline_cpu"]/r["baseline_moves"])
  pr=delta(r["candidate_proof"]/r["candidate_moves"],r["baseline_proof"]/r["baseline_moves"])
  # CPU is measured but order-sensitive on shared host; diagnostic only in this regime.
  z=(r["score"]-.5)+.05*nn+.02*pr
  groups[c].append(dict(family=r["family"],score_delta=r["score"]-.5,nn=nn,cpu=cpu,proof=pr,z=z))
 ledger["credited"].update(pending)
 updates={}
 for c,rs in groups.items():
  n=len(rs);z=sum(r["z"] for r in rs)/n;exponent=max(-1.,min(1.,z/.1*n/(n+8)))
  masses[c]*=math.exp(exponent)
  updates[c]=dict(families=n,mean_signal=z,log_multiplier=exponent,vector=rs)
 ledger["events"].append(dict(stage=stage,role=role,regime=regime,source=source,semantic_id=key,prior=prior,posterior_proposal=masses.copy(),updates=updates,diagnostic=diagnostic))
 return True
