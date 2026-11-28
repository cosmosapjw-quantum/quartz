from plan69 import D,T,read,sha,ARMS
import gzip,json
def main():
    p=read(D/'PLAN.json');fit=read(T/'FIT.json');ind=read(T/'INDEPENDENT.json');hv=read(T/'HIST_VERIFY.json');rc=read(T/'REGIME_COUNTEREXAMPLE.json')
    modes=('MAIN','ARCHIVE','NOVEL','TRANSFER');panels={m:read(T/(m+'_SUMMARY.json')) for m in modes};rp=read(T/'RAPFI_SUMMARY.json')
    locks={m:read(T/(m+'_LOCK.json')) for m in ('DEV',*modes,'RAPFI')}
    games=sum(x['counts']['games'] for x in locks.values());moves=sum(x['counts']['moves'] for x in locks.values())
    nn=sum(locks[m]['counts']['physical'] for m in ('DEV',*modes));rapfi_nn=locks['RAPFI']['counts']['nn']
    assert games==6668 and locks['DEV']['counts']['games']==2188 and all(locks[m]['counts']['probe_nn']==0 for m in ('DEV',*modes))
    promo={m:s['promotion'] for m,s in panels.items()}
    lines=['# Origin69: incremental geometric evidence','','## Scientific verdict',
    f"Primary benefit gates {promo}. Combined { {k:all(x[k] for x in promo.values()) for k in ('GEOM-CAP','GEOM-OLD')} }. No post-holdout selection. Parent Origin68 42e5e443cadef693a3cf7a0a81ad909c9279413e preserved.",
    '', '## Exact incremental completion graph',
    'Window singleton/pair reference counts, adjacency and dirty vertex update. Reversible own stone apply/unapply for each requested candidate. Counts match Origin68 definition, not minimax proof or 15x15 Renju. Native standalone Rust sidecar linked by Python ctypes, not a production engine integration. Fixed arrays, no alloc/realloc in measured 4096 warmed calls; 50321 random reversible candidates and independent full scan. Rust release 3 pass; old MCTS executable unchanged (previous Origin66 regression 671/0/89, not rerun here).',
    f"All safe candidate counts historical/new {hv['counts']}/{locks['DEV']['counts']['geometry_candidates']}, independent {ind['counts']}. CPU benchmark {hv['benchmark']}. Pair-only incremental not faster than Rust full, all-safe incremental faster; timings include Python output conversion, not full MCTS speed. Origin68 frozen G68 uses identical count features; no response purchases.",
    '', '## Data and model controls',
    f"New predecision unique union of MA4/GEOM/OLD discordant roots {p['population']}; 547 roots, 2188 actual two-regime games. Historical 789 roots and existing actual labels reused, no recounted games. TRAIN/CAL/LOCALTEST labels {fit['train_labels']}/{fit['cal_labels']}/{fit['localtest_labels']}; distinct families {fit['train_families']}/{fit['cal_families']}/{fit['localtest_families']}, exclusions {len(fit['excluded'])}; no TRAIN family/board leakage. 16 frozen tensor identities, 60 fresh four-ply opening families disjoint 32 prior locks. TRANSFER local labels never used in fit.",
    f"Two-part ridge .02, smoothed class prior .5, temperature grid fixed. CAP adds 21 quadratic OLD terms, GEOM 21 geometry features, nominal same dimension30 and parameter count but observed ranks {fit['ranks']}. G68 frozen parent model. Independent scalar gradients and temperatures {ind['heads']}. Model SHA {fit['models_sha256']}.",
    f"Continuation sensitivity {fit['sensitivity']}; actual opposite sign root {rc['cases'][0]['id']} in CAL, {rc['cases'][0]['labels2']}. Same board/evaluator/opponent, two different Q suffix policies. A fixed continuation score is policy-dependent, not equilibrium or minimax.",
    '', '|split/domain/regime/model|labels|NLL|Brier|conditional NLL|sign AUC|signed gain|always gain|switches|help/harm|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for k,z in fit['metrics'].items():
        lines.append(f"|{k}|{z['n']}|{z['nll']:.8f}|{z['brier']:.8f}|{z['conditional_nll']}|{z['sign_auc']}|{z['gain']:.8f}|{z['always_gain']:.8f}|{z['switch_count']}|{z['help']}/{z['harm']}|")
    lines += ['', 'Same-state actual local-policy contrasts, no independent IID assumption: '+str(ind['local'])]
    for panel,s in panels.items():
        lines+=['',f'## {panel} heldout arena',f"Actual {locks[panel]['counts']}. {'24 fresh families, seven fixed models' if panel=='MAIN' else '12 fresh families, three fixed models'}; both colors, every arm vs same B32.",'','|arm|games|W/D/L|score|Q NN/move|B NN/move|saving|CPU saving|signed utility|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            z=s['arms'][arm]['point'];c=s['arms'][arm]['counts']
            lines.append(f"|{arm}|{c['games']}|{c['wins']}/{c['draws']}/{c['losses']}|{z['score']:.9f}|{z['q_rate']:.9f}|{z['b_rate']:.9f}|{z['saving']:.9f}|{z['cpu_saving']:.9f}|{z['utility']:.9f}|")
        for k,x in s['contrasts'].items():
            lines.append(f"{k}: point score {x['point']['score']:.9f}, saving {x['point']['saving']:.9f}, signed utility {x['point']['utility']:.9f}; lower95 score {x['lower95']['score']:.9f}, saving {x['lower95']['saving']:.9f}, utility {x['lower95']['utility']:.9f}; utility CI {x['CI']['utility']}; gates {x['gates']}.")
        lines += [f"Primary gates {s['promotion']}; independent exact arithmetic bootstrap: {s['independent']}.", 'Mechanism: '+str(read(T/(panel+'_MECHANISM.json')))]
    lines+=['','## Rapfi separate fixed-cap comparison',f"Actual {locks['RAPFI']['counts']}; Q96/Q104 each vs identical Rapfi B128. {rp['points']}; score difference {rp['paired_delta_score']}, CI {rp['score_CI']}; saving difference {rp['paired_delta_saving']}, CI {rp['saving_CI']}. Not evidence for NN geometry transfer.",'','## Verification']
    audit={}
    for mode in ('DEV',*modes):
        with gzip.open(T/(mode+'_AUDIT.json.gz'),'rt') as f:audit[mode]=json.load(f)['proof']
    lines += [f"Actual new games {games}, moves {moves}, NN physical {nn}, Rapfi {rapfi_nn} calls; separate units. DEV2188, heldout NN4416, Rapfi64; four-game smoke excluded. Exact dirty/multiplicity 10393, Wolfram checks, standalone Rust unit 3 pass/0 fail and 50321 reversible candidates; allocator check { (T/'ALLOC_CHECK.log').read_text().strip() }. Full native/coordinate replay {audit}; independent 2672 labels, D4 candidate checks {ind['counts']['d4_candidate_checks']}, 150 metric groups. Exact solver "+str({k:v for k,v in read(T/'EXACT_ALL.json').items() if k!='rows'})+". Rapfi audit "+str(rp['proof'])+". No independent re-inference of all NN calls, no GPU/native subagents/new training seeds. R03 trailing whitespace and C05 EOF blank lines corrected before publication; no data-dependent changes. No main merge.",
    '', '## Original goal and next',
    'Original Jan28 PRD, Jan29 paper, initial README and frozen THESIS: decision-relevant information gain per resource. Exact reusable geometry state supports all-candidate low-cost observation and prospective resource decisions, not just halting; preserve proof, FREE, G68 and negative results. Fixed suffix dependence now has actual counterexample. Next study should separate policy-specific outcomes from robust decision value rather than pool contradictory labels: two-regime joint label table, bounded sign stability, matched-cost local action comparisons and cheap native evidence. Use frozen G68 vs refit/capacity controls; only prospective resident FOCUS/EXPAND purchase if reliable actual benefit, not another readout threshold fit. Generic asynchronous MERGE, average real-time P2, expert P3 remain open.']
    (T/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT',games,moves,nn,rapfi_nn,flush=True)
if __name__=='__main__':main()
