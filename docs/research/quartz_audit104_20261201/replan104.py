#!/usr/bin/env python3
"""Consume audit policy + preserved MathHarness masses into a concrete NEXT_PLAN.

This plans research; it does not launch games, fit an evaluator or change strength
weights. The allocation is a deterministic proposal budget, not a posterior.
"""
from pathlib import Path
import argparse
from fractions import Fraction
import hashlib
import json

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def allocate(masses, slots, floor):
    assert isinstance(slots,int) and isinstance(floor,int) and floor >= 0
    assert masses and slots >= len(masses)*floor
    m = {k:Fraction(str(v)) for k,v in masses.items()}
    assert all(v>0 for v in m.values())
    rest=slots-len(m)*floor
    total=sum(m.values())
    target={k:rest*v/total for k,v in m.items()}
    count={k:floor+int(v) for k,v in target.items()}
    order=sorted(m,key=lambda k:(-(target[k]-int(target[k])),k))
    for k in order[:slots-sum(count.values())]:
        count[k]+=1
    assert sum(count.values())==slots and min(count.values())>=floor
    return count

def build(policy, weights, policy_hash, weights_hash):
    assert policy['strength_credit']==0
    assert policy['strength_weights_sha256']==weights_hash
    assert policy['same_evaluator_required'] and policy['same_free_comparator_required']
    p=policy['pilot']; assert p['extra_physical_evaluations_per_context_cap']==4
    archive=policy['archive_mutations']
    quota=allocate(weights['masses'],archive['proposal_slots'],archive['minimum_per_retained_gene'])
    hard=policy['confirmation']
    blockers=[k for k in ['noninferiority_margin','effective_budget_matching_contract'] if hard[k] is None]
    if policy['classification']['practical_threshold'] is None:
        blockers.append('classification.practical_threshold')
    return dict(schema='quartz_audit104_generated_plan_v1',policy_sha256=policy_hash,
      weights_sha256=weights_hash,source_revision=policy['source_revision'],status='PLAN_GENERATED_NOT_EXECUTED',
      strength_credit=0,incumbent=policy['preserve_incumbent'],
      first_work_unit=dict(id='reply_probe_contract_and_native_endpoint',
        context_cap=p['historical_context_cap'],existing_continuation_labels=True,
        additional_node_evaluation_cap=p['historical_context_cap']*p['extra_physical_evaluations_per_context_cap'],
        common_root_evaluation_cap=p['historical_context_cap']*p['common_parent_root_evaluation_cap'],
        total_diagnostic_evaluation_cap=p['historical_context_cap']*(p['extra_physical_evaluations_per_context_cap']+p['common_parent_root_evaluation_cap']),
        channels=p['channels'],requires=['signed direct-return endpoint','proof/cache/legal receipts','parent no-buy equivalence']),
      ordered_discriminators=policy['primary_research_order'],
      mutation_slots=quota,mutation_mass_inputs=weights['masses'],
      total_proposal_slots=sum(quota.values()),positive_genes_retained=len(quota),
      scope='Proposal slots consume real historical weights; they do not allocate neural training loss or automatically execute physical trials.',
      external=policy['external'],confirmatory_blockers=blockers,
      next_action='Implement only the bounded reply-probe contract on the next authorized research continuation; freeze confirmation parameters before outcomes')

def self_test(policy, weights):
    assert allocate({'a':1,'b':1},5,1)=={'a':3,'b':2}
    assert allocate({'a':9,'b':1},12,1)=={'a':10,'b':2}
    assert allocate({'a':1,'b':1},2,1)=={'a':1,'b':1}
    rejected=0
    for masses,n,f in [({'a':0},1,1),({'a':1,'b':1},1,1),({'a':-1},1,1)]:
        try:
            allocate(masses,n,f)
        except AssertionError:
            rejected+=1
    assert rejected==3
    original=weights['masses']
    archive=policy['archive_mutations']
    a=allocate(original,archive['proposal_slots'],archive['minimum_per_retained_gene'])
    target=min(original,key=original.get)
    mutated=dict(original);mutated[target]*=100
    b=allocate(mutated,archive['proposal_slots'],archive['minimum_per_retained_gene'])
    assert a!=b and b[target]>a[target]
    assert set(a)==set(b)==set(original)
    return dict(status='completed',hand_calculated_cases=3,invalid_inputs_rejected=3,
                weight_consumption_counterfactual=dict(gene=target,slots_before=a[target],slots_after=b[target],production_weights_changed=False),
                gene_coverage=len(a),slots=sum(a.values()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--directory',type=Path,default=Path(__file__).resolve().parent)
    args=ap.parse_args();d=args.directory
    policyfile=d/'RESEARCH_ALLOCATION104.json'
    policy=json.loads(policyfile.read_text())
    weightfile=d/policy['strength_weights_file']
    weights=json.loads(weightfile.read_text())
    before=sha(weightfile)
    plan=build(policy,weights,sha(policyfile),before)
    check=self_test(policy,weights)
    assert sha(weightfile)==before
    for name,obj in [('NEXT_PLAN104.json',plan),('PLAN_CHECK104.json',check)]:
        (d/name).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(plan_status=plan['status'],slots=plan['total_proposal_slots'],
       genes=plan['positive_genes_retained'],diagnostic_call_cap=plan['first_work_unit']['total_diagnostic_evaluation_cap'],
       future_confirmatory_blockers=plan['confirmatory_blockers'],checks=check),sort_keys=True),flush=True)

if __name__=='__main__':
    main()
