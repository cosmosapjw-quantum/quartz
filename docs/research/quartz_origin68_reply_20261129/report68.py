from plan68 import D,T,read,sha,ARMS
import gzip,json
def main():
 p=read(D/'PLAN.json');fit=read(T/'FIT.json');ind=read(T/'INDEPENDENT.json');modes=('MAIN','ARCHIVE','NOVEL','TRANSFER')
 panels={m:read(T/(m+'_SUMMARY.json')) for m in modes};rp=read(T/'RAPFI_SUMMARY.json')
 locks={m:read(T/(m+'_LOCK.json')) for m in ('DEV',*modes,'RAPFI')}
 games=sum(x['counts']['games'] for x in locks.values());moves=sum(x['counts']['moves'] for x in locks.values())
 nn=sum(locks[m]['counts']['physical'] for m in ('DEV',*modes));rapfi_nn=locks['RAPFI']['counts']['nn'];diagnostic=locks['DEV']['counts']['diagnostic_probe_nn'];arena_probe=sum(locks[m]['counts']['probe_nn'] for m in modes)
 assert games==7084 and locks['DEV']['counts']['games']==3156 and diagnostic==3156
 promo={m:s['promotion'] for m,s in panels.items()}
 lines=['# Origin68: decision-relevant reply evidence','','## Scientific verdict',
 f"Primary benefit gates {promo}. Combined { {k:all(x[k] for x in promo.values()) for k in ('GEOM-OLD','REPLY-GEOM')} }. No post-holdout selection. Parent Origin67 d36527fd25ee03b44df72af87fd40ffe4a9e715e preserved.",
 '', '## Conditional signed information and two fixed suffixes',
 'Same four-visit MA4 prefix, compare VOTE fallback and MA4. Use only disagreements for development. Two-part factorization r=P(D!=0), q conditional nonzero label, gain=r times conditional signed mean. FREE and MA4 continuation after first move, identical B32 opponent. Equal mixture is new estimand; conditional outcomes not iid or minimax. GEOM observes unique completion windows, fork moves, response fraction; REPLY evaluates each candidate and one explicit opponent reply with the same frozen evaluator, no minimax guarantee. Extra direct queries separately counted and charged. Native binary unchanged; no prospective purchase policy.',
 f"Historical and new predecision disagreement census {p['population']}; 789 occurrences and {locks['DEV']['counts']}; all games new. TRAIN/CAL {fit['train_labels']}/{fit['cal_labels']} labels, {fit['train_families']}/{fit['cal_families']} families, exclusions {len(fit['excluded'])}, sensitivity {fit['sensitivity']}. 60 fresh four-ply D4 families disjoint 31 prior locks, 16 distinct fixed checkpoint tensor hashes, no new independent training seeds.",
 f"Fixed ridge .02, 3 variants and CONST marginal; independent scalar gradient and temperature reproduction {ind['heads']}. Models {fit['models_sha256']}.",
 '', '|split/domain/regime/model|labels|NLL|Brier|nonzero NLL|conditional NLL|nonzero sign AUC|signed gain|always gain|switches|help/harm|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
 for k,z in fit['metrics'].items():
  lines.append(f"|{k}|{z['n']}|{z['nll']:.8f}|{z['brier']:.8f}|{z['nonzero_nll']:.8f}|{z['conditional_nll']}|{z['sign_auc']}|{z['gain']:.8f}|{z['always_gain']:.8f}|{z['switch_count']}|{z['help']}/{z['harm']}|")
 for panel,s in panels.items():
  lines+=['',f'## {panel} heldout arena',f"Actual {locks[panel]['counts']}. {'24 fresh families, seven fixed models' if panel=='MAIN' else '12 fresh families, three fixed models'}; both colors, every arm vs same B32.",'','|arm|games|W/D/L|score|Q NN/move|B NN/move|saving|CPU saving|signed utility|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
  for arm in ARMS:
   z=s['arms'][arm]['point'];c=s['arms'][arm]['counts']
   lines.append(f"|{arm}|{c['games']}|{c['wins']}/{c['draws']}/{c['losses']}|{z['score']:.9f}|{z['q_rate']:.9f}|{z['b_rate']:.9f}|{z['saving']:.9f}|{z['cpu_saving']:.9f}|{z['utility']:.9f}|")
  for k,x in s['contrasts'].items():
   lines.append(f"{k}: point score {x['point']['score']:.9f}, saving {x['point']['saving']:.9f}, signed utility {x['point']['utility']:.9f}; lower95 score {x['lower95']['score']:.9f}, saving {x['lower95']['saving']:.9f}, utility {x['lower95']['utility']:.9f}; utility CI {x['CI']['utility']}; gates {x['gates']}.")
  lines += [f"Primary gates {s['promotion']}; independent exact arithmetic bootstrap: {s['independent']}.", 'Mechanism: '+str(read(T/(panel+'_MECHANISM.json')))]
 lines+=['','## Rapfi separate fixed-cap comparison',f"Actual {locks['RAPFI']['counts']}; Q96/Q104 each vs identical Rapfi B128. {rp['points']}; score difference {rp['paired_delta_score']}, CI {rp['score_CI']}; saving difference {rp['paired_delta_saving']}, CI {rp['saving_CI']}. Not evidence for NN reply transfer.",'','## Verification']
 audit={}
 for mode in ('DEV',*modes):
  with gzip.open(T/(mode+'_AUDIT.json.gz'),'rt') as f:audit[mode]=json.load(f)['proof']
 lines += [f"Actual new games {games}, moves {moves}, NN physical {nn} (includes {arena_probe} arena direct probes), separate {diagnostic} developmental diagnostic calls, Rapfi {rapfi_nn} calls; different units. DEV3156, heldout NN3864, Rapfi64; four-game smoke excluded. Three Python red-green tests and fit tracer; native unchanged (previous Origin66 Rust671/0/89; not rebuilt or rerun). Exact finite 6400 and Wolfram checks. Independent labels/features/gradients and 1808 D4 checks. Full replay {audit}; exact solver "+str({k:v for k,v in read(T/'EXACT_ALL.json').items() if k!='rows'})+". Rapfi audit "+str(rp['proof'])+". No independent re-inference of every NN output; no GPU/native subagents or new training seeds. NumPy stable gradient descent; prefit stray argument repair published separately C06A. R03 unpublished commit missing DERIVATION amended before push. No main merge.",
 '', '## Origin and next',
 'Original January PRD and paper, initial README and frozen THESIS: decision-relevant information gain per resource, not coverage or generic confidence. The two-part model separates importance and direction; GEOM/REPLY augment actual information rather than threshold. Scope restricted to discordant MA4-VOTE and two frozen continuation policies. Next step must distinguish conditional classification from actual counterfactual game effect and CPU cost, preserve existing proofs and FREE. No claim of full GVOC or matched mean real-time P2, generic parallel MERGE or expert P3. If cheap geometry has credible cross-panel benefit, integrate a native reusable geometric state channel and test prospective computation purchases with same-prefix continuation; if no all-panel benefit, use paired local labels and family-level calibration to identify missing evidence rather than threshold retuning.']
 (T/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT',games,moves,nn,diagnostic,arena_probe,rapfi_nn,flush=True)
if __name__=='__main__':main()
