from plan72 import D,T,P,read,sha,ARMS
import gzip,json
def main():
 p=read(D/'PLAN.json');fit=read(T/'FIT.json');ind=read(T/'INDEPENDENT.json');diag=read(T/'RESIDUAL_DIAGNOSTIC.json');modes=('MAIN','ARCHIVE','NOVEL','TRANSFER')
 panels={m:read(T/(m+'_SUMMARY.json')) for m in modes};rp=read(T/'RAPFI_SUMMARY.json')
 locks={m:read(T/(m+'_LOCK.json')) for m in ('DEV',*modes,'RAPFI')}
 games=sum(x['counts']['games'] for x in locks.values());moves=sum(x['counts']['moves'] for x in locks.values());nn=sum(locks[m]['counts']['physical'] for m in ('DEV',*modes));rapfi=locks['RAPFI']['counts']['nn'];dn=locks['DEV']['counts']['diagnostic_physical'];ex=locks['DEV']['counts']['extra_physical']
 assert games==10408 and locks['DEV']['counts']['games']==4824 and locks['DEV']['counts']['requests']==1608
 keys=('JOINT-J0','PAIR-SINGLE','PAIR-DIFF','PAIR-COMMON','PAIR-RAW');promo={m:s['promotion'] for m,s in panels.items()}
 lines=['# Origin72: differential evidence accumulation','','## Verdict',
 f"Primary gates {promo}; all panels { {k:all(x[k] for x in promo.values()) for k in keys} }; JOINT-J0 required for promotion. No post-holdout tuning. Parent Origin71 aea52d3d8023ba443c24b75541d83ef5c3d51afc preserved.",
 '', '## Native resident and actual joint belief',
 'Opt-in cap6 endpoint retains MA4 prefix and exact cache, allows one rival visit or two frozen visits rival then anchor, only for visited nonsingleton anchor plus two distinct eligible targets. Outside eligibility uses frozen O71 free choice. No purchase/observe repetition in live root. Proof bypass and static prepass bounds retained. Full Rust regression 674/0/89, 3 Python tests, protocol red-green, 48 old endpoint,16 STOP,32 single,32 paired first-visit and16 proof bypass checks across 16 frozen tensor identities. Actual game outcomes from independent fixed suffixes FREE and MA4 vs identical B32. Not production MERGE or 15x15 generalization.',
 'Joint latent mean contrasts on 61 feasible atoms, raw two-regime triplets retained. Exact support enumeration729 and compression/Jensen640. Coherent residual pair channel and deterministic marginal SINGLE/COMMON/DIFF, separate RAW channel same capacity. All use one joint prior and post-purchase recourse across three candidates. Gibbs Hessian null on utility common shift; Fisher response retained as diagnostic not purchase bonus. Residual predictive coding is a lossy test, not biological evidence. See DERIVATION.md and SOURCES.md.',
 '', '## Actual development and frozen models',
 f"Population {p['population']}, actual {locks['DEV']['counts']}. 804 fresh unique root states, 4824 actual games, 1608 resident pair diagnostics, 11228 separate physical diagnostic calls including 3188 marginal calls. No old labels reused in new joint prior fit. TRAIN/CAL/LOCALTEST {fit['splits']}; excluded {fit['excluded']}; exact family and board separation. 60 new opening families disjoint 35 prior locks; 16 frozen checkpoints, not independent new training seeds.",
 f"Model {fit['model_sha256']}; fitted heads {fit['fit']}; independent gradients {ind['heads']}; compression checks {ind['compression_checks']}; outcome counts {ind['counts']}.",
 '', '|split/domain|signal|posterior NLL|posterior Brier|EVSI|MI|Fisher|smooth|always-acquire net|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for k,m in fit['groups'].items():
  for v,x in m['metrics'].items():
   z=x['point']
   if v=='PRIOR':lines.append(f"|{k}|{v}|{z['nll']:.9f}|{z['brier']:.9f}|NA|NA|NA|NA|NA|")
   else:lines.append(f"|{k}|{v}|{z['posterior_nll']:.9f}|{z['posterior_brier']:.9f}|{z['evsi']:.9g}|{z['mi']:.9g}|{z['fish']:.9g}|{z['smooth']:.9g}|{z['always_net']:.9f}|")
 for k,m in fit['groups'].items():
  lines+=['',f"## {k} local actual policies and diagnostic",str(ind['groups'][k]),'Channel diagnostics '+str(m['metrics'])]
 lines+=['','## Exploratory post-fit residual scale','Fixed bins collapse: all 966 TRAIN residual pairs central. This is information loss from representation, not proof residual signals worthless. Continuous residual scale and correlations, frozen model unchanged: '+str(diag['groups'])]
 for panel,s in panels.items():
  lines+=['',f'## {panel} heldout arena',f"Actual {locks[panel]['counts']}. {'24 fresh families, seven fixed models' if panel=='MAIN' else '12 fresh families, three fixed models'}; two colors, all arms vs same B32.",'','|arm|games|W/D/L|score|Q NN/move|B NN/move|saving|CPU saving|signed utility|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
  for arm in ARMS:
   z=s['arms'][arm]['point'];c=s['arms'][arm]['counts'];lines.append(f"|{arm}|{c['games']}|{c['wins']}/{c['draws']}/{c['losses']}|{z['score']:.9f}|{z['q_rate']:.9f}|{z['b_rate']:.9f}|{z['saving']:.9f}|{z['cpu_saving']:.9f}|{z['utility']:.9f}|")
  for k,x in s['contrasts'].items():lines.append(f"{k}: point score {x['point']['score']:.9f}, saving {x['point']['saving']:.9f}, signed utility {x['point']['utility']:.9f}; lower95 score {x['lower95']['score']:.9f}, saving {x['lower95']['saving']:.9f}, utility {x['lower95']['utility']:.9f}; utility CI {x['CI']['utility']}; gates {x['gates']}.")
  lines += [f"Primary gates {s['promotion']}; independent exact arithmetic bootstrap {s['independent']}.", 'Mechanism: '+str(read(T/(panel+'_MECHANISM.json')))]
 lines+=['','## Rapfi separate fixed-cap comparison',f"Actual {locks['RAPFI']['counts']}; Q96/Q104 each vs identical Rapfi B128. {rp['points']}; score difference {rp['paired_delta_score']}, CI {rp['score_CI']}; saving difference {rp['paired_delta_saving']}, CI {rp['saving_CI']}. Not transfer of new joint policy.",'','## Verification']
 audit={}
 for mode in ('DEV',*modes):
  with gzip.open(T/(mode+'_AUDIT.json.gz'),'rt') as f:audit[mode]=json.load(f)['proof']
 lines += [f"Actual new games {games}, moves {moves}, game NN physical {nn}, separate diagnostic NN physical {dn} (marginal {ex}), Rapfi {rapfi} calls. DEV4824, heldout NN5520, Rapfi64; smoke and parity excluded. Full independent native/coordinate replay {audit}; independent census and gradients {ind['counts']}. Exact solver "+str({k:v for k,v in read(T/'EXACT_ALL.json').items() if k!='rows'})+". Rapfi audit "+str(rp['proof'])+". No independent re-inference of every NN output, no GPU/native subagents/new training. R07 unpublished omitted files amended; protocol receipt field test repaired; NumPy scalar JSON serialization fixed, frozen MODEL byte-identical; no post-holdout design change. No main merge.",
 '', '## Drift and next',
 'Original THESIS P1 expected simple regret reduction per cost, not another score bonus. Verified resident differential acquisition is genuine progress, but quantization failure and joint prior sample sparsity are negative evidence. Preserve Origin71 O71 as research reference, exact multi-target support and resident72. Next study continuous or TRAIN-scale standardized observation innovations, directly compare residual vs raw and prior mean calibration under joint support; examine network representation collapse and deeper non-redundant observations before further purchase models. Treat common/contrast evidence within statistical mechanics, predictive coding and evidence accumulation as falsifiable hypotheses. Original A1 P2, mean real-time resource budget, generic parallel MERGE, P3 remain open.']
 (T/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT',games,moves,nn,dn,ex,rapfi)
if __name__=='__main__':main()
