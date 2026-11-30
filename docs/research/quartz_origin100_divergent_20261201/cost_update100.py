from paths100 import *
import copy
def main():
 t=read(D/'TIMING100.json');a=read(D/'MAIN_ANALYSIS100.json');s=read(D/'MATHHARNESS100.json')
 assert s['history'][-1]['stage']=='100:C07' and t['queries']==114 and t['physical_calls']==5100
 eid='100:measured_cost:'+sha(D/'TIMING100.json');assert eid not in s['origin100_updates']
 m=copy.deepcopy(s['masses']);b=dict(s['bank']);x=t['totals']['FULL99'];y=t['totals']['LEAN100']
 ratios={k:y[k]/x[k] for k in ['total_cpu_ns','native_cpu_ns','python_cpu_ns','external_cpu_ns','response_bytes']}
 s['measured_cost100']=dict(evidence=eid,ratios=ratios,totals=t['totals'],rapfi_active=t['rapfi_cluster']['active'],
  nn_cpu_ms_per_game={arm:v['summary']['cpu_ms'] for arm,v in a['lanes']['NN']['arms'].items()},
  scope='Measured cost ledger only; reused-state timing and arena cost projection add zero independent win likelihood. No arbitrary CPU price substituted for the frozen call price.',
  proposal_requirement='Future implementation candidates should model controller CPU as well as evaluator calls; frozen100 models remain unchanged.')
 s['evidence'].append(dict(id=eid,kind='measured_runtime_cost',credits={},before=m,after=copy.deepcopy(m),scope=s['measured_cost100']['scope']))
 s['origin100_updates'].append(eid);assert s['bank']==b and s['masses']==m
 write(D/'MATHHARNESS100.json',s)
 p=t['rapfi_cluster']['active'];cv=lambda k:p[k]['median']/1e6;ci=lambda k:[v/1e6 for v in p[k]['cluster_median_bootstrap95']]
 text=['# C08 measured performance','',
 'Observed exit0:114 serial randomized paired queries on19 audited states (12Rapfi,7generic),57pairs,5100physical evaluator calls. Both paths used the same frozen current100 binary and delta1; every pair preserved chosen move, root/pair statistics and physical calls. Three repetitions perstate. No games or strength evidence added.','',
 '|Measured total over57queries/path|FULL99|LEAN100|Relative change|','|---|---:|---:|---:|']
 for k,unit in [('total_cpu_ns',1e9),('native_cpu_ns',1e9),('python_cpu_ns',1e9),('external_cpu_ns',1e9),('response_bytes',1)]:
  text.append(f'|{k}|{x[k]/unit:.6f}|{y[k]/unit:.6f}|{100*(ratios[k]-1):+.3f}%|')
 text+=['','CPU rows above are seconds, response row is bytes. Mixed-lane totals are descriptive; expensive GNU evaluator calls dominate totalCPU.','',
 f'For11active Rapfi states, state-cluster median nativeCPU delta is{cv("native_cpu_ns"):.6f}ms with conditional95% interval{ci("native_cpu_ns")}. TotalCPU median delta is{cv("total_cpu_ns"):.6f}ms with interval{ci("total_cpu_ns")}, which includes zero. Median response reduction is{-p["response_bytes"]["median"]:.0f}bytes peractivequery.','',
 'The primitive eliminates two full snapshots and full-edge validation scans in compact mode; fullaudit remains available. Per-state generic CPU results vary and only one state/lane was timed. Host load was about23–25 and the machine was not reserved. There is direct evidence of lower native bookkeeping/serialization cost in the tested Rapfi states, but no universal end-to-end speed claim.','',
 'NN observed concurrent arena CPUms/game: '+json.dumps(s['measured_cost100']['nn_cpu_ms_per_game'],sort_keys=True)+'. Zero additional same-history NN calls does not mean zero controller cost; the new heads are slower than compact GEOM here.','',
 'MathHarness cost ledger updated once with this exact timing evidence. Mutation/proposal bank and fitted models are unchanged at this stage; no replayed state receives additional game-strength credit. C07 formula/prices remain fixed.','',
 'Raw and source locks: TIMING_PLAN100.json,TIMING_FREEZE100.json,TIMING100.json. Multigame posthoc same-path arena timing is in MULTITIMING100.json and is separate from this randomized serial trial.']
 (D/'PERFORMANCE100.md').write_text('\n'.join(text)+'\n')
 write(D/'COST_UPDATE100.json',dict(evidence=eid,ratios=ratios,bank_unchanged=b,code=sha(Path(__file__)),timing=sha(D/'TIMING100.json')))
 print('COST_UPDATE100',ratios)
if __name__=='__main__':main()
