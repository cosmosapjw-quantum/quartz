"""Reconstruct every suite outcome on the observer side from saved wire data."""
from pathlib import Path
import json,gzip,sys,collections,math
sys.path.insert(0,str(Path.cwd()))
from tools.quartz174 import arena as a
from tools.release.reanalyze_arena174 import direct_bt_cluster_bootstrap
from c05_schedule import openings
root=Path(sys.argv[1])
def read(path):return json.loads(path.read_text())
def trial(i):
    d=root/'raw/suites'/f'control{i}'
    assert (d/'done').is_file()
    ls=[p.parent for p in d.glob('trial.*/exit') if p.read_text().strip()=='0']
    assert len(ls)==1
    return ls[0]
assert read(trial(0)/'negative.json')['rejected']
recs={}
out={}
hashes=[]
for i in range(1,7):
    d=trial(i)
    s=read(next(d.glob('suite*.json')))
    assert s['base_seed']==2026121650+i
    sha=s.get('checkpoint_sha256',s.get('rapfi_weight_sha256'))
    hashes.append(sha)
    stream=iter(map(json.loads,gzip.open(d/'calls.jsonl.gz')))
    def get(cmd):
        r=next(stream)
        assert r['request']['cmd']==cmd and 'failure' not in r and 'error' not in r['response']
        return r
    seen={}
    total=0
    for p in s['pairs']:
        lane=p['lane']
        assert p['arm_a_eval_sha256']==p['arm_b_eval_sha256']==sha
        if lane not in seen:
            first=get('configure_prod')
            second=get('configure_prod')
            assert first['response']['evaluator_sha256']==second['response']['evaluator_sha256']==sha
            cfg={x['side']:x['response'] for x in [first,second]}
            op=get('sample_openings')
            ops=op['response']['openings']
            if i<5:assert ops==openings(lane,op['request']['seed'],'confirmation',16 if i==1 else 32)
            seen[lane]=0
        assert seen[lane]==p['pair_id']
        st=ops[p['pair_id']]
        seen[lane]+=1
        assert p['opening_hash']==st['opening_hash']
        assert len(p['games'])==2
        for swap,g in enumerate(p['games']):
            assert g['a_player']==1-2*swap and g['swap']==bool(swap)
            for _ in range(2):assert get('configure_prod')['response']['configured']
            moves=st['moves'].copy()
            player=st['next_player']
            status='cap'
            for k in range(g['a_moves']+g['b_moves']):
                r=get('move')
                q,b=r['request'],r['response']
                side=first['side'] if player==g['a_player'] else second['side']
                assert r['side']==side and r['rtt_ns']>0 and q['moves']==moves
                assert b['evaluator_loaded'] and b['evaluator_sha256']==sha and b['observer_sha256']==cfg[side]['observer_sha256']
                assert q['controller_mode']==(s['a_ctrl'] if side==first['side'] else s['b_ctrl'])
                total+=1
                moves.append(b['move_str'] if lane=='chess' else b['chosen_idx'])
                if b['next_is_terminal']:
                    assert k+1==g['a_moves']+g['b_moves']
                    status={-1:'loss',0:'draw',1:'win'}[b['next_outcome_p1']*g['a_player']]
                    break
                player=b['next_player']
            assert status==g['status'] and moves==g['moves']
            if status=='cap':assert len(moves)==a.PRIMARY_MAX_PLIES[lane]+a.CONTINUATION_EXTRA_PLIES.get(lane,0)
    assert next(stream,None) is None
    assert len(seen)==(9 if i<=4 else 1) and set(seen.values())=={16 if i==1 else 32 if i<=4 else 136}
    recs[s['suite_id']]=s['pairs']
    score=a.compute_manski_and_hoeffding(s['pairs'],k=1,alpha_k=.025,n_boot=10000,boot_seed=s['base_seed']%100000)
    assert score==s['stats']
    out[i]=dict(name=s['suite_id'],evaluator=sha,moves=total,stats=score)
assert hashes[1]==hashes[2] and hashes[4]==hashes[5]
assert sum(r['stats']['total_games'] for r in out.values())==2560
bt=direct_bt_cluster_bootstrap(recs,2000,2026121699)
prim=[out[i]['stats'] for i in (1,2,3,4)]
spec=dict(same_evaluator_verified_100pct=True,primary_gpu_suites_macro_score_min=min(w['macro_capped_midpoint'] for w in prim),primary_gpu_suites_lower95_min=min(w['cluster_bootstrap_10k']['capped_midpoint_ci95'][0] for w in prim),primary_gpu_suites_per_lane_failures=sum(len(w['per_lane_failures']) for w in prim),rapfi_freestyle_and_fair_score_min=min(out[i]['stats']['macro_capped_midpoint'] for i in (5,6)))
# Frozen four-player cohort. Historical edges only within the same Combo171 evaluator.
edges=[]
for i,opponent in [(2,'fixed_v5eb'),(3,'budget_alloc')]:
    w=out[i]['stats']
    edges.append(('quartz_prod',opponent,w['total_W']+.5*(w['total_D']+w['total_C_cap']),w['total_games']))
for path,k,c,d in [(a.DOC171,'suite3_combo171_alloc_vs_fixed','budget_alloc','fixed_v5eb'),(a.DOC172,'suite2_combo171_alloc_gpu_vs_fixed','budget_alloc_gpu','fixed_v5eb'),(a.DOC172,'suite3_combo171_alloc_gpu_vs_alloc','budget_alloc_gpu','budget_alloc')]:
    row=read(path/'arena_summary.json')['suites'][k]
    assert row['checkpoint_sha256']==hashes[1]
    edges.append((c,d,row['total_wins_a']+.5*row['total_draws'],row['total_games']))
league=a.fit_bradley_terry_elo(['quartz_prod','budget_alloc','budget_alloc_gpu','fixed_v5eb'],edges,reference_id=None)
elo=league['players']['quartz_prod']['elo']-league['players']['fixed_v5eb']['elo']
se=league['_pairwise_se_fn']('quartz_prod','fixed_v5eb')
spec.update(bt_mle_quartz_prod_vs_fixed_elo_min=elo,bt_mle_quartz_prod_vs_fixed_elo_ci95_lo_min=elo-1.96*se)
clauses=read(Path('docs/production/PRODUCTION_GATES_SPEC.json'))['gates']['G_PROD_06']['clauses']
tests={k:(v==clauses[k]['value'] if clauses[k]['op']=='==' else v>=clauses[k]['value']) for k,v in spec.items()}
direct_bt_sensitivity=bt['elo']>=0 and bt['cluster_bootstrap95'][0]>=-15
bounds_sensitivity=all(w['macro_bound_L']>=.5 and w['cluster_bootstrap_10k']['bound_L_ci95'][0]>=.45 for w in prim) and all(out[i]['stats']['macro_bound_L']>=.5 for i in (5,6))
tests['terminals']=all(r['stats']['all_lanes_have_terminal'] for r in out.values())
tests['o5']=read(root/'direct192.json')['passed']
result=dict(negative=True,suites=out,spec=spec,tests=tests,bt=bt,league_edges=edges,league_se=se,legacy_censoring="midpoint for G_PROD_06 only, caps unresolved in O5",direct_sensitivity=direct_bt_sensitivity,bounds_sensitivity=bounds_sensitivity,release=False)
(root/'arena.json').write_text(json.dumps(result,allow_nan=False,indent=1))
print(tests)
