from pathlib import Path
import hashlib,json,itertools,math,sys,subprocess
R=Path('/home/cosmosapjw/quantum/research/quartz_origin77_context_20261129');D=R/'docs/research/quartz_origin94_frg_20261130';T=R.parent/'quartz_origin94_frg_run_20261130'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
f=read(D/'FREEZE94.json');m=read(D/'CANDIDATES94.json');p=read(D/'PLAN94.json');selected=read(D/'MODEL94.json')
out={'head':subprocess.check_output(['git','-C',str(R),'rev-parse','HEAD'],text=True).strip(),'checks':[]}
def check(name,condition,**details):
 assert condition,(name,details)
 out['checks'].append(dict(name=name,passed=True,**details))
check('candidate_and_execution_freeze',sha(D/'CANDIDATES94.json')==f['candidates']=='7da7435c4a0b5953d3f634ca87f901e69ff307c849bece7e178ae55fc04c9816' and all(sha(R/n)==h for n,h in f['files'].items()),locked_files=len(f['files']))
check('frozen_NN_binary',sha(T/'mcts_frozen93')==f['nn_binary']==p['frozen_binary'],sha256=sha(T/'mcts_frozen93'))
weights=m['weights'];bank={k:v['multiplicity'] for k,v in weights.items()}
check('actual_mutation_bank_total',sum(bank.values())==16384 and all(type(n)==int and n>0 for n in bank.values()),bank=bank)
total=sum(v['mass'] for v in weights.values())
check('bank_probabilities_match_consumed_multiplicity',all(abs(v['bank_probability']-v['multiplicity']/16384)<1e-15 and abs(v['probability']-v['mass']/total)<1e-15 for v in weights.values()))
check('weight_update_uses_actual_association',all(abs(v['mass']-v['prior']*math.exp(max(-1.,min(1.,v['association']*v['families']/(v['families']+8)/.05))))<1e-12 for v in weights.values()))
wr=[]
for name,g in m['candidates'].items():
 if g['spec']['kind']!='WITNESS':continue
 models=list(g['model'].values())
 check('common_witness_across_stages_'+name,all(z==models[0] for z in models))
 z=models[0];A=z['law_context_gains'];nc=len(A[0])
 values={mask:min(sum(row[j]*((mask>>j)&1) for j in range(nc)) for row in A) for mask in range(1<<nc)}
 best=max(values,key=lambda mask:(values[mask],-mask.bit_count(),-mask))
 check('stored_deterministic_optimum_'+name,best==z['mask'] and abs(values[best]-z['objective'])<1e-12,mask=best,objective=values[best],policies=len(values),vertices=len(A))
 wr.append(name)
check('all_checkpoint_assets_unchanged',all(sha(v['path'])==v['sha256'] for v in p['models'].values()),checkpoints=list(p['models']))
counts={sp:sum(j['split']==sp for j in p['jobs']) for sp in ('TRAIN','CAL','ARENA')}
check('planned_fresh_split_sizes',counts=={'TRAIN':16,'CAL':12,'ARENA':48} and len({json.dumps(j['family'],sort_keys=True) for j in p['jobs']})==76,counts=counts)
cal=selected['integer_sums'];N=selected['episodes'];baseline=('COMPACT_GEOM','SX2')
valid=[a for a in m['candidates'] if cal[a][0]>=max(cal[b][0] for b in baseline) and 100*cal[a][1]-cal[a][2]>max(100*cal[b][1]-cal[b][2] for b in baseline)]
winner=max(valid,key=lambda a:(100*cal[a][1]-cal[a][2],-cal[a][2],a)) if valid else 'COMPACT_GEOM'
check('strict_CAL_selection_from_integer_totals',winner==selected['selected'] and selected['candidates']==f['candidates'] and N==72,selected=winner,valid_candidates=valid)
rp=read(D/'RAPFI_PLAN94.json');rm=read(D/'RAPFI_MODEL94.json')
check('Rapfi_executed_code_and_assets',sha(D/'rapfi94.py')==rp['source'] and sha(rp['binary'])==rp['binary_sha256'] and sha(rp['bridge'])==rp['bridge_sha256'] and all(sha(v['path'])==v['sha256'] for v in rp['assets']))
check('Rapfi_TRAIN_CAL_model_binding',rm['train_model']==sha(D/'RAPFI_TRAIN_MODEL94.json') and rm['cal_lock']==sha(T/'RAPFI_CAL_LOCK.json') and rm['model']==read(D/'RAPFI_TRAIN_MODEL94.json')['model'])
rvalid=[a for a,z in rm['cal'].items() if z['d']>=0 and z['net']>0]
rwin=max(rvalid,key=lambda a:rm['cal'][a]['net']) if rvalid else 'Q64'
check('Rapfi_CAL_selection',rwin==rm['selected'],selected=rwin,valid_candidates=rvalid)
out['evidence_scope']='read-only independent artifact/optimizer/selection checks; no games or model refits'
out['hashes']={n:sha(D/n) for n in ['CANDIDATES94.json','MODEL94.json','FREEZE94.json','policy94.py','fit94.py','common94.py','rapfi94.py','rapfi_audit94.py','RAPFI_MODEL94.json']}
print('C9_RESULT_JSON='+json.dumps(out,sort_keys=True))
