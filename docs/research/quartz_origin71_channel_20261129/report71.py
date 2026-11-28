from plan71 import D,T,P,read,sha,ARMS
import json,gzip
def main():
    p=read(D/'PLAN.json');fit=read(T/'FIT.json');ind=read(T/'INDEPENDENT.json');diag=read(T/'READOUT_DIAGNOSTIC.json')
    modes=('MAIN','ARCHIVE','NOVEL','TRANSFER');panels={m:read(T/(m+'_SUMMARY.json')) for m in modes};rp=read(T/'RAPFI_SUMMARY.json')
    locks={m:read(T/(m+'_LOCK.json')) for m in ('DEV',*modes,'RAPFI')}
    games=sum(x['counts']['games'] for x in locks.values());moves=sum(x['counts']['moves'] for x in locks.values())
    nn=sum(locks[m]['counts']['physical'] for m in ('DEV',*modes));rapfi=locks['RAPFI']['counts']['nn'];dn=locks['DEV']['counts']['diagnostic_physical'];ex=locks['DEV']['counts']['extra_physical']
    assert games==12776 and locks['DEV']['counts']['games']==7192 and locks['DEV']['counts']['requests']==2289
    promo={m:s['promotion'] for m,s in panels.items()};keys=('COND-POOL','COND-NOBUY','COND-CUTG','COND-CUTS')
    lines=['# Origin71: state-conditional observation and computational partition','','## Verdict',
    f"Primary gates {promo}; all panels { {k:all(x[k] for x in promo.values()) for k in keys} }; required promotion COND-POOL and COND-NOBUY across all four panels. No post-holdout choice. Parent Origin70 b2b5696b8727fb3633ccf79e829ba17c4daa52bb preserved.",
    '', '## Actual resident acquisition and causal intervention scope',
    'Native binary and source identical to Origin70 (its actual regression 674/0/89, not rerun). 16 checkpoint tensor identities and six-game/two-request smoke verified. Python-only conditional likelihood, actual Rust resident prefix and selected one extra visit or STOP. No added geometry NN. All 33 prior features preserved. 136-feature conditional log-linear likelihood, fixed ridge .02, TRAIN-only centering and pooled offset; 25 latent classes enumerated at inference, no actual terminal D or Z before purchase. Fixed .002 price and same acquisition/readout logic. Refit prior shared by NOBUY/POOL/COND/CUTG/CUTS; O70 original BAYES frozen, G68 original geometry frozen. CUTG/CUTS set centered input block and coupling products to zero in likelihood only; actual prior, board, target, observed leaf and native search unchanged. Computational edge intervention, not physical IIT phi, consciousness, or Blackwell garbling. Gibbs smooth value and Fisher diagnostic retained without an extra bonus.',
    '', '## Mathematical results',
    'Conditional optimal expected log-loss improvement = I(Z;X|D,c) under true distribution. KL(J||Jcut)=KL(q||qcut)+E_q KL(p_z||p_cut_z), posterior regret upper sqrt(2 E_q KL). Model-internal bound, no empirical guarantee. 567 exact posterior/decision arithmetic checks, numerical KL residual 2.22e-16 and Wolfram normalization and martingale. See DERIVATION.md and SOURCES.md.',
    '', '## Actual development',
    f"Population {p['population']}, union 1307 actual unresolved root states from prior MA4/NOBUY/ROB0, exact seed/history/color dedup. Actual {locks['DEV']['counts']}. All 7192 new actual fixed-suffix continuation games, 2289 distinct diagnostic requests; diagnostic calls {dn}, marginal {ex}. Parent O70 historical TRAIN only reused; no old games counted again. TRAIN/CAL/LOCALTEST {fit['splits']}; exclusions {fit['excluded']}; no TRAIN canonical board/family overlap CAL/LOCALTEST. TRANSFER never fit. Two continuations paired. New 60 families disjoint 34 prior locks, 16 fixed tensors not new independent training seeds.",
    f"Model hashes {fit['model_sha256']}; prior/channel fit {fit['fit']}; independent gradient norms {ind['gradient_norms']} and partition checks {ind['partition_checks']}.",
    '', '|split/domain|variant|conditional NLL|Z NLL|prior NLL|posterior NLL|prior Brier|posterior Brier|mean EVSI|MI|actual pair net|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,m in fit['metrics'].items():
        for v,x in m.items():
            z=x['point'];lines.append(f"|{k}|{v}|{z['conditional_nll']:.9f}|{z['z_nll']:.9f}|{z['prior_nll']:.9f}|{z['post_nll']:.9f}|{z['prior_brier']:.9f}|{z['post_brier']:.9f}|{z['evsi']:.9f}|{z['mi']:.9f}|{z['always_pair_net']:.9f}|")
    for k,m in fit['metrics'].items():
        lines+=['',f"## {k} diagnostic", 'Predictive counts: '+str({v:x['counts'] for v,x in m.items()}),'Local actual policies: '+str(fit['local'][k]),'Exact-weight independent local contrasts: '+str(ind['local_contrasts'][k]),'Explicit computational cut KL and observed outcomes: '+str(fit['cuts'][k])]
        for v in ('O70','COND'):lines.append(f"Free target readout {v}: {diag['groups'][k+':'+v]}")
    for panel,s in panels.items():
        lines+=['',f'## {panel} heldout arena',f"Actual {locks[panel]['counts']}. {'24 fresh families, seven fixed models' if panel=='MAIN' else '12 fresh families, three fixed models'}; two colors; all arms vs same B32.",'','|arm|games|W/D/L|score|Q NN/move|B NN/move|saving|CPU saving|signed utility|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
        for arm in ARMS:
            z=s['arms'][arm]['point'];c=s['arms'][arm]['counts']
            lines.append(f"|{arm}|{c['games']}|{c['wins']}/{c['draws']}/{c['losses']}|{z['score']:.9f}|{z['q_rate']:.9f}|{z['b_rate']:.9f}|{z['saving']:.9f}|{z['cpu_saving']:.9f}|{z['utility']:.9f}|")
        for k,x in s['contrasts'].items():
            lines.append(f"{k}: point score {x['point']['score']:.9f}, saving {x['point']['saving']:.9f}, signed utility {x['point']['utility']:.9f}; lower95 score {x['lower95']['score']:.9f}, saving {x['lower95']['saving']:.9f}, utility {x['lower95']['utility']:.9f}; utility CI {x['CI']['utility']}; gates {x['gates']}.")
        lines += [f"Primary gates {s['promotion']}; independent exact arithmetic bootstrap {s['independent']}.", 'Mechanism: '+str(read(T/(panel+'_MECHANISM.json')))]
    lines+=['','## Rapfi separate fixed-cap comparison',f"Actual {locks['RAPFI']['counts']}; Q96/Q104 each vs identical Rapfi B128. {rp['points']}; score difference {rp['paired_delta_score']}, CI {rp['score_CI']}; saving difference {rp['paired_delta_saving']}, CI {rp['saving_CI']}. Not evidence for conditional NN policy transfer.",'','## Verification']
    audit={}
    for mode in ('DEV',*modes):
        with gzip.open(T/(mode+'_AUDIT.json.gz'),'rt') as f:audit[mode]=json.load(f)['proof']
    lines += [f"Actual new games {games}, moves {moves}, game NN physical {nn}, separate diagnostic NN physical {dn} (marginal {ex}), Rapfi {rapfi} calls. DEV7192, heldout NN5520, Rapfi64; smoke excluded. Two Python red-green tests, native unchanged from Origin70 with previous 674/0/89 regression. All native/coordinate replay {audit}; independent census, labels and scalar gradients {ind['counts']}. Exact solver "+str({k:v for k,v in read(T/'EXACT_ALL.json').items() if k!='rows'})+". Rapfi audit "+str(rp['proof'])+". No independent re-inference of every NN output, no GPU/native subagents/new training seeds. R03 unpublished path omission amended before push; no model or design changes. No post-test tuning or main merge.",
    '', '## Drift and next',
    'Original Jan28 PRD and Jan29 paper, initial README and frozen THESIS P1 posterior decision-loss reduction per compute. Conditional observation model and cut interventions test whether the information channel rather than another utility bonus has decision-relevant content. Preserve verified resident seam, proof, geometry7, old negative evidence. Actual transition model is computational and observation-specific; no physical IIT claim. The original P2 A1 comparator, average real-time resource budget, P3 expert signature, generic parallel MERGE remain open. Next must address observed prior or channel calibration failure without tuning frozen holdout. See ORIGIN_WATCHDOG.md.']
    (T/'REPORT.md').write_text('\n'.join(lines)+'\n');print('REPORT',games,moves,nn,dn,ex,rapfi,flush=True)
if __name__=='__main__':main()
