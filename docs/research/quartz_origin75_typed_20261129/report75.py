"""Render Origin75 measured evidence; never infer promotion from aggregate score."""
from pathlib import Path
from collections import Counter, defaultdict
import json
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/(name+'.json')).read_text())
def main():
    modes=('MAIN','ARCHIVE','NOVEL','TRANSFER')
    keys=('ADAPT-C0','FRONT-LEAF','FRONT-LEAF2','FRONT-CUT','HARD-FRONT','C0-MA4','FRONT-C0','CUT-C0')
    fit=read('FIT'); i=read('INDEPENDENT'); c=i['counts']; late=read('LATE_ORACLE'); exact=read('EXACT_ALL')
    dev=read('DEV_LOCK')['counts']; locks=[read(m+'_LOCK')['counts'] for m in modes]; rap=read('RAPFI_LOCK')['counts']; rs=read('RAPFI_SUMMARY')
    allm={m:read(m+'_SUMMARY') for m in modes}; mech=defaultdict(Counter)
    for m in modes:
        for k,v in read(m+'_MECHANISM')['contrasts'].items():mech[k].update(v)
    games=dev['games']+sum(x['games'] for x in locks)+rap['games']
    moves=dev['moves']+sum(x['moves'] for x in locks)+rap['moves']
    physical=dev['physical']+sum(x['physical'] for x in locks)
    assert games==8506 and moves==69876 and physical==586675
    assert c['census_roots']==487 and c['requests']==4383 and c['frontier_contractions']==23
    assert c['proof_-1']==20 and c['proof_1']==3 and c['minimax_loss_policy_win']==14
    assert late['root_actions']==480 and late['reply_checks']==3480 and late['trace_checks']==80290
    assert exact['roots']==exact['independent_complete']==0
    assert not any(allm[m]['contrasts']['ADAPT-C0']['benefit'] for m in modes)
    assert all(allm[m]['contrasts']['C0-MA4']['benefit'] for m in modes)
    assert mech['CUT-C0']['same_history']==552 and mech['HARD-C0']['same_history']==552
    o=['# Origin75: typed tactical frontier','',
       '**Disposition: implementation-verified; adaptive acquisition NOT_PROMOTED.**',
       'C0 remains the frozen research reference. Retain bounded frontier as a verified optional operation, not an always-on policy.','',
       '## Actual compute and identity','',
       f'Games {games} = {dev["games"]} development + {sum(x["games"] for x in locks)} independent NN arena + {rap["games"]} Rapfi. Moves {moves}. Game physical NN {physical}; development diagnostic physical {dev["diagnostic_physical"]}, extra {dev["extra_physical"]}; Rapfi evaluator calls {rap["nn"]} (separate).',
       'All NN games Quartz vs the same checkpoint B32; Rapfi Q96/Q104 each separately vs same Rapfi B128. No cross-evaluator games. Fresh locked 60 opening families; 16 fixed pretrained checkpoints. No post-holdout refit.','',
       '## Typed frontier and empirical labels','',
       f'{c["frontier_nodes"]} frontier nodes, {c["frontier_replies"]} replies, {c["frontier_resolved"]} resolved replies; {c["frontier_contractions"]} singleton contractions ({c["proof_-1"]} losses, {c["proof_1"]} wins). {c["minimax_loss_policy_win"]} of {c["proof_-1"]} proved-losing actions win at least one of two actual fixed suffixes. Preserve proof soundness and empirical opponent-dependent utility as distinct objects. PROOF_WITNESSES.json contains exact source identities.','',
       f'Independent typed checks: {i["channels_verified"]} channels, {i["conditional_groups_verified"]} conditional groups, {i["heldout_summary_checks"]} heldout summary checks. CPU reference {fit["cpu_ref_ns"]} ns/NN. No independent reinference of each NN output.','',
       '## Arena outcome (points)','',
       '|Panel|C0 score|ADAPT score|FRONT score|LEAF score|LEAF2 score|C0 combined utility|ADAPT combined utility|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for m,s in allm.items():
        a=s['arms'];o.append('|'+m+'|'+'|'.join(f'{a[k]["point"]["score"]:.6f}' for k in ('C0','ADAPT','FRONT','LEAF','LEAF2'))+'|'+ '|'.join(f'{a[k]["point"]["combined_utility"]:.6f}' for k in ('C0','ADAPT'))+'|')
    o+=['','## Paired gates (CPU-inclusive; point and one-sided lower95)','',
        '|Panel|Contrast|Combined point|Lower95|All gates|','|---|---|---:|---:|---|']
    for m,s in allm.items():
        for k in keys:
            a=s['contrasts'][k];o.append(f'|{m}|{k}|{a["point"]["combined_utility"]:.8f}|{a["lower95"]["combined_utility"]:.8f}|{"PASS" if a["benefit"] else "FAIL"}|')
    o+=['','ADAPT fails all four combined benefit gates. FRONT vs typed LEAF and LEAF2 passes MAIN/NOVEL/TRANSFER but not ARCHIVE; this is not benefit over C0. FRONT-CUT never passes. CUT and HARD each have 552/552 identical C0 histories; time can differ. C0 vs MA4 passes all four scoped gates.','',
        '## Mechanism totals','']
    for k in ('ADAPT-C0','FRONT-CUT','CUT-C0','HARD-C0','FRONT0-C0'):
        o.append(f'- {k}: '+json.dumps(dict(mech[k]),sort_keys=True))
    o+=['', 'ADAPT buys 424 frontier requests (no extra NN at common roots), but diverges in 165/552 games and has 4866 more total physical NN evaluations across both players, with 2 improved and 6 worse outcomes. Zero marginal NN does not imply zero trajectory cost.','',
        '## Rapfi (exploratory caps only)','',json.dumps(rs['points'],sort_keys=True),
        f'Q96-Q104 score {rs["paired_delta_score"]:.8f} CI {rs["score_CI"]}; saving {rs["paired_delta_saving"]:.8f} CI {rs["saving_CI"]}. No new frontier transfer claim.','',
        '## Exact validation and limits','',
        f'Constructed reachable late 7x7: {late["root_actions"]} action intervals, {late["reply_checks"]} reply intervals, {late["trace_checks"]} trace intervals exhaustively checked; {late["root_singletons"]} singleton root intervals. Natural exact audit eligible roots = {exact["roots"]}, not a nonzero natural exact check. Rust 676 passed, 0 failed, 89 ignored; Python 2/2. Legacy/new parity total 160. CPU only, no native subagents. See AUDIT_REPAIRS.md.','',
        '## Next: Origin76 budget redistribution','',
        'No more same-leaf or typed-channel refits without fresh evidence. Return to original P2: equal observed mean CPU/time redistribution of saved easy-state budget into hard states. Lock old A1 legacy baseline and C0, uniform vs redistributed compute, independent timing calibration and fixed budget tolerance, paired fresh families. Enforce nonnegative dual update lambda_next=max(0,lambda+eta*(C-B)); no retrospective gate tuning, no intrinsic FEP/IIT reward. Measure whole-game trajectory resource and controller overhead, not only marginal cost. Keep P3 expert search signatures diagnostic; general MERGE, expert equivalence, and 15x15 scaling remain open.']
    (D/'REPORT.md').write_text('\n'.join(o)+'\n')
    print(f'REPORT verified totals games={games}, moves={moves}, NN={physical}, diagnostics={dev["diagnostic_physical"]}, Rapfi={rap["nn"]}, ADAPT gates 0/4, C0-MA4 4/4')
if __name__=='__main__':main()
