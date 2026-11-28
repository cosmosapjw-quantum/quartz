from plan73 import D,T,read,sha,ARMS
from collections import Counter
def main():
 f=read(D/'FIT.json');ind=read(D/'INDEPENDENT.json');dg=read(D/'DIAGNOSTIC.json');pl=read(D/'PLAN.json');rp=read(D/'RAPFI_SUMMARY.json')
 panels=('MAIN','ARCHIVE','NOVEL','TRANSFER');p=[read(D/(k+'_SUMMARY.json')) for k in panels];dev=read(D/'DEV_LOCK.json')['counts']
 locks=[read(D/(k+'_LOCK.json'))['counts'] for k in panels]
 out=['# Origin73: entropic coupling and continuous innovation','', '## Decision','', 'NO_PROMOTION. Adopt support-constrained marginal preservation and C0 semantic baseline as verified research infrastructure; retain O71 as frozen decision baseline. Do not promote any acquisition policy. Gaussian conditional observation model and order-9 quadrature remain limited. No post-test tuning.', '', '## Provenance and scope','',f'Parent {pl["parent_plan_sha256"]} (plan hash); frozen model SHA256 {sha(D/"MODEL.json")}; 60 fresh D4 families disjoint from {pl["prior_families"]} families in {len(pl["prior_locks"])} previous locks; 16 fixed pretrained checkpoints. All NN games same-evaluator B32, Rapfi fixed caps independently vs same B128. No new network training, no native subagent, no GPU. Native resident72 binary and sources verified byte-identical to parent; prior Rust suite not rerun. No independent NN inference.','',f'New DEV: {dev}; fit splits {f["splits"]}; exclusions {f["excluded"]}; historical TRAIN only. Independently reproduced counts: {ind["counts"]}.','', '## Derived and checked','', 'Finite CDF compatibility iff the two marginals admit a coupling supported on |i-j|<=4 (common quantile construction). Strictly positive empirical reference on feasible cells; KL projection with IPF, tolerance 1e-12, fallback on infeasibility or cap. Preserves O71 marginal means and no-buy action. R07 exact checks: 100 CDF/quantile and 21 affine KL; 3 Python tests. Continuous innovation, common/differential projections, same-model affine posterior invariance, weighted ridge and shared covariance (TRAIN only). Gaussian not asserted physical truth. EVSI via mixture Gauss-Hermite; n=9 frozen policy; n=15/21 diagnostic only. Gibbs and Fisher retained as diagnostics, not intrinsic reward.', '', '## Fit and held-out root diagnostics','']
 for sp in ('CAL','LOCALTEST'):
  g=f['groups'][sp+':ALL'];out += [f'### {sp}', '', f'IPF: {g["projection"] if "projection" in g else {k:v for k,v in g.items() if k not in ("metrics","local","quadrature","quadrature_by_mode","convergence")}}', '', '| mode | metrics |','|---|---|']
  for k,v in g['metrics'].items():out.append(f'| {k} | {v} |')
  out+=['','| policy | local actual forced outcomes / costs |','|---|---|']
  for k,v in g['local'].items():out.append(f'| {k} | {v} |')
  out += ['',f'Independent replay summary: { {k:v for k,v in ind["groups"][sp].items() if k not in ("metrics","local")} }','']
 out += ['## Actual paired arena', '', 'Each arm plays against identical evaluator baseline, never directly vs another Quartz arm. Utility is actual mean score minus .002 times actual Q NN evaluations per game; paired differences aggregate trajectory-dependent costs. Cluster bootstrap by opening family; one-sided 95% lower bound for benefit.','']
 for panel,s,l in zip(panels,p,locks):
  out += [f'### {panel}', '', str(l), '', '| Policy | Score | NN saving | CPU saving | Utility |','|---|---:|---:|---:|---:|']
  for k in ARMS:
   a=s['arms'][k]['point'];out.append(f'| {k} | {a["score"]:.8f} | {a["saving"]:.8f} | {a["cpu_saving"]:.8f} | {a["utility"]:.8f} |')
  out+=['','| Contrast | Utility difference | one-sided lower95 | benefit |','|---|---:|---:|---|']
  for k,c in s['contrasts'].items():out.append(f'| {k} | {c["point"]["utility"]:.8f} | {c["lower95"]["utility"]:.8f} | {c["benefit"]} |')
  out+=['',f'Primary promotion: {s["promotion"]}','']
 mech=Counter();base=Counter()
 for panel in panels:
  m=read(D/(panel+'_MECHANISM.json'))['contrasts'];mech.update(m['JOINT-C0']);base.update(m['C0-O71'])
 assert base['episodes']==base['same_history']==552 and base['delta_both_physical']==0 and base['delta_score2']==0
 out+=['## Mechanism','',f'C0/O71 exact matched histories and actual cost: {dict(base)}.',f'JOINT vs C0: {dict(mech)}. Cross-target switches possible; no general score/utility benefit. The actual 347 extra purchased visits and common-prefix marginal 279 are different from whole-game cost changes.','', '## Frozen tail / quadrature diagnostic','',f'Scope: {dg["scope"]}.']
 for k,v in dg['tail'].items():out+=['',f'{k}: {v}']
 for k,v in dg['arena'].items():out+=['',f'{k} quadrature: { {q:x for q,x in v.items() if q!="rows"} }']
 out+=['','TRANSFER root 626 dominates the op5 Gaussian loss; posterior assigns extremely small mass to the true zero-contrast atom. Continuous representation is not enough when the likelihood is overconfident under shift. Retain case; never delete from evaluation or tune on it. No exact-solver eligible root occurred; exact coverage 0 (not a passed new exact proof).','', '## Separate Rapfi experiment','',str(rp),'','## Historical drift and next','', 'See ORIGIN_WATCHDOG.md. Origin74: TRAIN-only robust Student-t or contamination-mixture observation model, calibrated scale and predictive-tail coverage; latent-free negative control; keep exact I-projection/C0. First test posterior calibration and reliability, compare costed purchase only on new family locks. Consider structured/deeper tactical evidence if robust residuals still fail. No replacement of simple-regret objective with intrinsic bonuses. Production real-time matched time, general MERGE and expert P3 unresolved.','']
 (T/'REPORT.md').write_text('\n'.join(out))
 print('games',dev['games']+sum(x['games'] for x in locks)+sum(x['games'] for x in rp['counts'].values()),'moves',dev['moves']+sum(x['moves'] for x in locks)+sum(x['moves'] for x in rp['counts'].values()),'NN physical',dev['physical']+sum(x['physical'] for x in locks),'diagnostic',dev['diagnostic_physical'],'Rapfi calls',sum(x['Qnn']+x['Bnn'] for x in rp['counts'].values()))
 print('C0 exact',base['same_history'],'JOINT',dict(mech));print('primary',[(k,s['promotion']) for k,s in zip(panels,p)])
if __name__=='__main__':main()
