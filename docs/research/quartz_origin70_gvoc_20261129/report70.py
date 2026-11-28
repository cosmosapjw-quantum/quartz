from plan70 import D,T,read,sha,ARMS
import gzip,json
def main():
    p=read(D/'PLAN.json');fit=read(T/'FIT.json');ind=read(T/'INDEPENDENT.json');info=read(T/'INFO_DIAGNOSTIC.json')
    modes=('MAIN','ARCHIVE','NOVEL','TRANSFER');panels={m:read(T/(m+'_SUMMARY.json')) for m in modes};rp=read(T/'RAPFI_SUMMARY.json')
    locks={m:read(T/(m+'_LOCK.json')) for m in ('DEV',*modes,'RAPFI')}
    games=sum(x['counts']['games'] for x in locks.values());moves=sum(x['counts']['moves'] for x in locks.values())
    nn=sum(locks[m]['counts']['physical'] for m in ('DEV',*modes));rapfi_nn=locks['RAPFI']['counts']['nn'];diag=locks['DEV']['counts']['diagnostic_physical'];ex=locks['DEV']['counts']['extra_physical']
    assert games==10726 and locks['DEV']['counts']['games']==5142 and locks['DEV']['counts']['requests']==1641
    promo={m:s['promotion'] for m,s in panels.items()};keys=('BAYES-NOBUY','FISH-BAYES','EFE-BAYES','ROB-ROB0')
    lines=['# Origin70: policy-dependent information-geometric GVOC','','## Verdict',
    f"Primary gates {promo}; all panels { {k:all(x[k] for x in promo.values()) for k in keys} }. No post-holdout choice or promotion unless all. Parent Origin69 b88904f2904a45400d4ea5da9d0eeaa32a30706e preserved.",
    '', '## Actual resident acquisition',
    'Opt-in Rust research endpoint retains Node and External cache after four MA4 visits; computes exact geometry for all safe candidates, sends prefix and available distinct FOCUS/EXPAND targets; receives strict one op0/5/6. STOP no extra calls; purchase one visit with at most one physical call. Proof bypass. Frozen search readout preserved, external actual played move documented. No generic production MERGE or across-move resident tree claim. Full native regression 674 passed/0 failed/89 ignored; protocol red on old, green on new, 96 old endpoint/48 resident/16 proof parity with 16 checkpoints. Geometry kernel unchanged. Build/IPC/host model time all included in CPU accounting.',
    '', '## Statistical mechanics and cognition',
    'Joint categorical D=(FREE,MA4) on 25 values; learned p(D|X,c), train-only L(z|D,c), posterior p_z by Bayes. Model conditional channel independence is a hypothesis. Restricted recourse: no-buy best over both targets and anchor, bought pair permits anchor or observed target; no cross-target posterior. BAYES exact EVSI vs NOBUY. FISH is the second-order Gibbs smooth response (not hard EVSI), EFE adds .02 score/nat MI to instrumental acquisition, ROB uses posterior-wise min regime means, ROB0 no-buy robust. Cost .002/physical call, prospective conservative cost1; tau .1. EFE-inspired not literal active inference, IIT-inspired co-information diagnostic not causal phi. Both diagnostic inequalities EVSI<=sqrt(Var(g_z))/2 and <=sqrt(I/2) checked. See DERIVATION.md, SOURCES.md, INFO_DIAGNOSTIC.json.',
    '', '## Actual development census',
    f"Population {p['population']}, 930 actual unresolved root occurrences and 1641 distinct target probes. Actual {locks['DEV']['counts']}. New games 5142, independent raw receipt and historical census verification {ind['counts']}. Separate diagnostic NN calls {diag} including {ex} marginal extra; not games. No label from unplayed actions or exact minimax. TRAIN/CAL/LOCALTEST {fit['splits']}; exclusions {fit['excluded']}. TRANSFER never fit. Families and canonical boards separated before labels. 16 fixed tensor hashes (not independent new seeds), 60 fresh families disjoint 33 prior locks.",
    f"Model rank {fit['fit']['rank']}, gradient {fit['fit']['grad']}, independent {ind['train_gradient_norm']}, temperature {read(D/'MODEL.json')['joint']['temperature']}, grid {fit['fit']['temperature_grid']}. Model SHA {fit['model_sha256']}. Actual joint label counts {fit['fit']['train_classes']}/{fit['fit']['cal_classes']}.",
    '', '|split/domain|variant|pairs|NLL prior|NLL post|Brier prior|Brier post|Z NLL|mean MI|mean EVSI|real pair acquisition net|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,m in fit['metrics'].items():
        for variant,z in m.items():
            lines.append(f"|{k}|{variant}|{z['n']}|{z['nll_prior']:.9f}|{z['nll_post']:.9f}|{z['brier_prior']:.9f}|{z['brier_post']:.9f}|{z['nll_observation']:.9f}|{z['predicted']['mi']['mean']:.9f}|{z['predicted']['evsi']['mean']:.9f}|{z['realized_pair_acquisition_net']:.9f}|")
    for k,m in fit['metrics'].items():
        z=m['JOINT'];lines+=['',f"{k}: actual joint contrast counts {z['counts']}; predicted information values {z['predicted']}; Fisher MAE/bias {z['fish_mae']}/{z['fish_bias']}, Fisher KL MAE/bias {z['fisher_kl_mae']}/{z['fisher_kl_bias']}; empirical pooled MI/co-info {z['empirical_mi_pooled']}/{z['empirical_coinfo_pooled']}; observational correlations coinfo, MI, Fisher, EVSI with actual pair net {z['corr_coinfo_realized_pair_net']}, {z['corr_mi_realized_pair_net']}, {z['corr_fish_realized_pair_net']}, {z['corr_evsi_realized_pair_net']}."]
        lines+=['Local actual policies: '+str(fit['local'][k]),'Local contrasts with exact weighted outcomes: '+str(ind['actual_policy_contrasts'][k])]
    lines+=['','Information diagnostics '+str(info['groups'])]
    for panel,s in panels.items():
        lines+=['',f'## {panel} heldout arena',f"Actual {locks[panel]['counts']}. {'24 fresh families, seven fixed models' if panel=='MAIN' else '12 fresh families, three fixed models'}; both colors; every arm independently against same evaluator B32.",'','|arm|games|W/D/L|score|Q NN/move|B NN/move|saving|CPU saving|signed utility|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            z=s['arms'][arm]['point'];c=s['arms'][arm]['counts']
            lines.append(f"|{arm}|{c['games']}|{c['wins']}/{c['draws']}/{c['losses']}|{z['score']:.9f}|{z['q_rate']:.9f}|{z['b_rate']:.9f}|{z['saving']:.9f}|{z['cpu_saving']:.9f}|{z['utility']:.9f}|")
        for k,x in s['contrasts'].items():
            lines.append(f"{k}: point score {x['point']['score']:.9f}, saving {x['point']['saving']:.9f}, signed utility {x['point']['utility']:.9f}; lower95 score {x['lower95']['score']:.9f}, saving {x['lower95']['saving']:.9f}, utility {x['lower95']['utility']:.9f}; utility CI {x['CI']['utility']}; gates {x['gates']}.")
        lines += [f"Primary gates {s['promotion']}; independent exact arithmetic bootstrap {s['independent']}.", 'Mechanism: '+str(read(T/(panel+'_MECHANISM.json')))]
    lines+=['','## Rapfi separate fixed-cap comparison',f"Actual {locks['RAPFI']['counts']}; Q96/Q104 each vs identical Rapfi B128. {rp['points']}; score difference {rp['paired_delta_score']}, CI {rp['score_CI']}; saving difference {rp['paired_delta_saving']}, CI {rp['saving_CI']}. Not evidence for transfer of new policy.",'','## Verification']
    audit={}
    for mode in ('DEV',*modes):
        with gzip.open(T/(mode+'_AUDIT.json.gz'),'rt') as f:audit[mode]=json.load(f)['proof']
    lines += [f"Actual new games {games}, moves {moves}, game NN physical {nn}, separate diagnostic NN physical {diag} (marginal {ex}), Rapfi {rapfi_nn} calls. DEV5142, heldout NN5520, Rapfi64; smoke and parity excluded. Exact martingale/Jensen1620 and Wolfram, Python 3 tests, Rust 674/0/89. All resident/native/coordinate replay {audit}; independent {ind['counts']} and scalar fit. Exact solver "+str({k:v for k,v in read(T/'EXACT_ALL.json').items() if k!='rows'})+". Rapfi audit "+str(rp['proof'])+". No independent re-inference of every NN output, no GPU/native subagents/new training seeds. No post-test tuning or main merge.",
    '', '## Drift and next',
    'Original January PRD and paper, initial README and frozen THESIS P1 posterior decision-loss reduction per compute, not heuristic surface. This is a true local prospective calculation choice with same-prefix reuse and separate free geometry; no claim P1 universal or original P2/P3/P4. Next should address actual observed channel failure or success, not multiply arbitrary scores. Consider coherent X-dependent observation likelihood and decision-relevant likelihood ratio, explicit fixed-policy utility vs robust regret, learning from actual observation before prospective allocation. IIT causal-partition experiment requires intervention-defined subsystem dynamics, not merely observational co-information. Preserve full history and negative results, generic MERGE and real mean-time budget remain open.']
    (T/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT',games,moves,nn,diag,ex,rapfi_nn,flush=True)
if __name__=='__main__':main()
