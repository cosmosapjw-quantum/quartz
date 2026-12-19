"""Reconstruct a fresh clause table. No imports from historical approval code."""
import sys,re,math,subprocess,json,hashlib,operator,gzip,statistics,collections,copy
from pathlib import Path
import numpy as np
assert __debug__
t=Path(str(Path.cwd())+'_run')
y=t/'attempt-7'
b=Path('/mnt/extdrive/QuartzResearch/quartz_v12_convergence_backups')
def git(*a):return subprocess.check_output(['git',*a],text=True).strip()
def read(p):return json.loads(p.read_text())
def one(pattern):
    p,=y.glob(pattern)
    return p
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def rows(p):
    with gzip.open(p) as f:yield from map(json.loads,f)
def pct(v):return statistics.quantiles(v,n=100,method='inclusive')[94]
specpath=Path('docs/production/PRODUCTION_GATES_SPEC.json')
inp=read(y/'C08/inputs.json')
assert sha(specpath)==inp['spec']=='88612c878d3d11f7b50158332003e182288c03f59bce2c62cfd8216242f73d9c'
spec=read(specpath)
commit=git('rev-parse','HEAD')
binary=sha(t/'bins/rc-v12')
assert commit==inp['commit']=='2cf67f9b14be72e47a03e8064bb44ad38b49ecad'
assert binary==inp['candidate']=='d39ed07be322b1e9259f9124e55086f6769605db40041ced6024ea705325f42e'
gates=list(spec['gates'])
assert gates==['G_PROD_%02d'%i for i in range(1,9)]
clauses={g+'.'+k:v for g,r in spec['gates'].items() for k,v in r['clauses'].items()}
def check(request):
    assert request['binary']==binary and request['commit']==commit
    assert set(request['clauses'])==set(clauses) and len(clauses)==51
    for key,v in request['clauses'].items():
        rule=clauses[key]
        assert rule=={k:x for k,x in v.items() if k not in ('measured','sources')}
        if 'lane_fail_def' in rule:assert rule['lane_fail_def']=='score < 0.40 OR upper95 < 0.50'
        value=v['measured']
        assert isinstance(value,bool)==isinstance(rule['value'],bool)
        assert type(value) in (bool,int,float) and math.isfinite(value)
        assert {'==':operator.eq,'<=':operator.le,'>=':operator.ge}[rule['op']](value,rule['value']),key
        assert v['sources'] and all(sha(y/p)==h for p,h in v['sources'].items())
        assert v==table[key]
    assert set(request['invariants'])==set(spec['invariants']) and all(z['verified'] is True for z in request['invariants'].values())
table={}
def add(i,values,*paths):
    g=gates[i-1]
    for key,val in values.items():
        name=g+'.'+key
        assert name not in table
        table[name]={**clauses[name],'measured':val,'sources':{str(p.relative_to(y)):sha(p) for p in paths}}
c=y/'C06/raw'
q=y/'C07/raw'
live=one('C07/raw/live/trial.*/verify_g*.json')
v=read(live)
assert v['binary_sha256']==binary and v['observer166_rs_sha256']==sha(Path('src/mcts/observer166.rs'))
def cargo(mode):
    assert (c/(mode+'.exit')).read_text().strip()=='0'
    ok,failed=re.findall(r'test result: ok\. (\d+) passed; (\d+) failed;', (c/(mode+'.log')).read_text())[-1]
    return int(ok),int(failed)
passed,failed=cargo('release')
assert cargo('foundry')[0]>=900
for name,success in v[gates[0]]['exact_rust_tests_verified'].items():
    assert success and name+' ... ok' in (c/'release.log').read_text()
add(1,dict(rust_release_unit_tests_fail=failed),c/'release.log')
for i in [1,2]:
    d=v[gates[i-1]]
    if i==2:
        for game in ['othello6','tictactoe']:
            k='exact_regret_'+game
            assert d[k+'_quartz_prod']-d[k+'_fixed']==d[k+'_quartz_prod_le_fixed']
        assert d['plastic_ctm_us_per_tick_max']==d['observer_bench']['observers']['plastic_ctm']['us_per_tick']
    add(i,{k:d[k] for k in spec['gates'][gates[i-1]]['clauses'] if k!='rust_release_unit_tests_fail'},live)
persp=one('C07/raw/live/trial.*/verify_9*.json')
pers=read(persp)
assert len(pers['lane_perspective_checks'])==9 and all(v['samples']>0 for v in pers['lane_perspective_checks'].values())
assert pers['live_odd_ply_perspective_test']['passed'] and pers['live_rust_key169_test']['test']+' ... ok' in (c/'release.log').read_text()
assert read(q/'chess.log')['games']==500
add(4,dict(chess_codec_500_games_mismatches=read(q/'chess.log')['mismatches'],all_9_lanes_perspective_and_odd_ply_mismatches=sum(x['mismatches'] for x in pers['lane_perspective_checks'].values()),key169_six_component_perturbation_false_hits=pers['key169_six_component_perturbation_false_hits']),persp,q/'chess.log',c/'release.log')
tiers=sorted(q.glob('wire*/trial.*/tier.json'))
assert len(tiers)==2 and {read(f)['checkpoint'] for f in tiers}==set(inp['models'].values())
assert all(read(f)['binary']==binary and read(f)['batch_tiers']==[1,12,48] and len(read(f)['lanes'])==9 for f in tiers)
add(4,dict(tier_1_12_48_cuda_graph_max_abs_err=max(read(f)['tier_1_12_48_cuda_graph_max_abs_err'] for f in tiers)),*tiers)
srv=read(c/'server.json')
assert srv['legacy_v5_eb_5lane_60rec_checked']==60 and read(c/'legacy.json')['candidate']==binary
assert srv['server_tt_stats_live_prod']['peak_bytes']/2**20==srv['server_1200_query_tt_pool_peak_mib_max']
assert srv['rollback_tt_stats_live']['peak_bytes']==srv['rollback_tt_reuse_0_peak_bytes']
add(5,{k:srv[k] for k in spec['gates'][gates[4]]['clauses']},c/'server.json',c/'legacy.json')
for size in [6,8]:
    f=q/f'o{size}.json'
    assert read(f)['games']==500 and read(f)['size']==size
    add(7,{f'openspiel_othello{size}_500_games_mismatches':read(f)['mismatches']},f)
cells=read(q/'external.json')['cells']
assert len(cells)==19 and all(len(x['rows'])==8 for x in cells)
illegal=[r for cell in cells for r in cell['rows'] if not (r.get('legal') is True or r.get('resignation') or r.get('reason')=='resign' or r.get('move')=='resign')]
add(7,dict(external_8_engines_available_count=len({x['engine'] for x in cells}),external_8_engines_illegal_moves=len(illegal)),q/'external.json')
full=(c/'full.log').read_text().splitlines()[-1]
assert (c/'full.exit').read_text().strip()=='0' and '1047 passed, 9 skipped' in full
assert (c/'replay.log').read_text().count('= 222 evidence inputs. Byte-identical:')==1
sk=['quartz_idea_foundry_skeleton.'+x for x in ('zip','patch')]
assert all(git('rev-parse','HEAD:'+f)==git('hash-object',f) for f in sk)
add(8,dict(cargo_test_release_failures=failed,cargo_test_release_passed_min=passed,cargo_test_idea_foundry_failures=cargo('foundry')[1],pytest_full_suite_failures=sum(map(int,re.findall(r'(\d+) failed',full))),historical_replay_220_inputs_pass='= 222 evidence inputs.' in (c/'replay.log').read_text(),provenance_skeleton_files_untouched=not git('diff','b66c0388','HEAD','--',*sk)),*[c/(k+'.log') for k in ['release','foundry','full','replay']])
print('preflight',len(table))
def compat(w):
    d,=w.glob('gates/compat/trial.*')
    server,arena=[read(d/name) for name in ('server.json','arena.json')]
    ident=read(w/'inputs.json')
    assert server['binary_sha256']==arena['binary_sha256']==ident['candidate']
    assert server['checkpoint_sha256']==arena['checkpoint_sha256']==ident['models']['fit171_p0_s1711_alloc_spread.pt']
    groups=collections.defaultdict(list)
    over=block=0
    for line in rows(d/'requests.jsonl.gz'):
        q,r=line['request'],line['response']
        if q['cmd']!='move' or q['seed']<1740470:continue
        if 'error' in r:
            assert r['error_code']=='terminal_state'
            continue
        assert r['evaluator_sha256']==server['checkpoint_sha256'] and q['budget_us']==8000
        ns=round(r['wall_ms']*1e6)
        groups[(q['seed']-1740470)//100].append(ns)
        over+=ns>12000000
        block+=int(r['block0_overrun'])
    assert len(groups)==9 and sum(map(len,groups.values()))==server['total_queries']
    assert over==server['search_gt12_count'] and block==server['search_block0_overruns']
    m=max(map(pct,groups.values()))/1000
    assert abs(m-server['max_lane_search_p95_ms']*1000)<1e-7
    count=0
    for i,item in enumerate(rows(d/'games.jsonl.gz')):
        data=item['reply']
        mt=data['move_times170']
        count+=len(mt)
        for side in [True,False]:
            times=[x[5] for x in mt if x[3]==side]
            m=max(m,pct(times)/1000)
            over+=sum(x>12000000 for x in times)
        block+=data['block0_overruns_a']+data['block0_overruns_b']
    assert i==8 and count==arena['total_moves']
    reserve=max(r['peak_vram_reserved_MiB'] for r in [server,arena])
    gate=read(w/'confirmation.json')['P_compat']
    assert abs(m-gate['search_p95_us'])<1e-7 and over==gate['gt12'] and block==gate['block0'] and reserve==gate['reserved_mib']
    return dict(hard_budget_8ms_all_9_lanes_p95_us_max=m,hard_budget_8ms_queries_gt_12ms_count=over,hard_budget_8ms_block0_overruns=block,gpu_peak_vram_mib_max=reserve)
if sys.argv[1:]==['fixture']:
    print('predecessor unit check only',compat(t/'attempt-5/C08'))
    sys.exit()
add(4,compat(y/'C08'),*(one('C08/gates/compat/trial.*/'+f) for f in ('requests.jsonl.gz','games.jsonl.gz','server.json','arena.json')))
h=y/'C09'
review=read(h/'review.json')
assert review['P0']==review['P1']==[]
audit=h/'raw/audit.log'
log=audit.read_text()
assert re.search(r'\b14 passed in ',log) and not re.search(r'\b(SKIPPED|FAILED|ERROR)\b',log)
assert 'test_rapfi_yxshowforbid_dense_board_parity PASSED' in log
boards=read(h/"raw/renju.json")
assert boards["boards"]==305 and boards["empty"]>=40000 and boards["forbidden"]>=200
boardfile=h/'raw/renju-boards.jsonl'
matches=list(map(json.loads,boardfile.open()))
assert len(matches)==len({tuple(x[1]) for x in matches})==305
assert sum(b.count(0) for _,b,_,_ in matches)==boards['empty']
assert sum(len(x) for _,_,x,_ in matches)==boards['forbidden']
assert all(x==z for _,_,x,z in matches)
add(7,dict(rapfi_renju_305_boards_mismatches=len(boards['mismatches']),adversarial_audit_pytest_passed=len(re.findall(' PASSED',log)),adversarial_audit_pytest_skipped=len(re.findall(' SKIPPED',log))),audit,h/'raw/renju.json',boardfile)
r=y/'A01/raw'
rep=read(r/'report.json')
assert rep['commit']==commit and rep['absolute_host_paths_in_binary']==0 and rep['matches_expected']
add(3,dict(git_archive_clean_rebuild_exit_code=int((r/'build.exit').read_text()),bit_identical_sha256_match=rep['sha256_a']==rep['sha256_b']==binary,portable_avx2_fma_dispatch_no_native_flag=rep['bench_observer']['avx2_fma'] and rep['no_target_cpu_native'],no_target_cpu_native_in_build_flags=rep['no_target_cpu_native']),r/'report.json',r/'build.exit')
rc=read(y/'C10/rc.json')
assert rc['commit']==commit and rc['binary']==binary and rc['models']==inp['models'] and rc['observers']==inp['observers']
assert rc['source']==(r/'source.sha256').read_text().split()[0]
assert all(sha(b/'release'/k)==v for k,v in rc['artifacts'].items())
G=y/'G01';T=y/'G02'
league=json.loads(subprocess.check_output([sys.executable,'-B',t/'scripts/league12.py',G,T]))
weights=read(r/'weights.json')
assert weights['count']==81 and weights['teacher_free']==81
league['multigen_all7_teacher_free_I9']=weights['teacher_free']==81 and weights['active']==[7]
add(6,league,h/'games.json',G/'arena.json',T/'training.json',T/'models.sha256',r/'weights.json',one('G02/raw/multi/trial.*/fits.jsonl'),*[one(f'G01/raw/suites/control{i}/trial.*/suite*.json') for i in range(1,7)])
assert len(table)==51
o5=read(G/'direct192.json')
p8=read(h/'wire.json')['p8']
assert o5['games']==3456 and o5['lower95']==review['games']['lower95'] and o5['lower95']>=.48
assert len(p8)==2 and all(z['upper']<=8 for z in p8.values())
assert read(y/'C08/split_post.json')['intersection']==0
assert all(read(G/'arena.json')[k] for k in ('negative','direct_sensitivity','bounds_sensitivity'))
assert not git('diff','d62739947','HEAD','--','src/mcts/controller166.rs','src/mcts/observer166.rs','tools/quartz174/train.py')
assert len(inp['observers'])==7
invariants={'I9_teacher_free':league['multigen_all7_teacher_free_I9'],'cpu_observer_role':v[gates[1]]['observer_does_not_override_controller_action'],'shared_architecture':len(o5['lanes'])==9 and weights['active']==[7],'same_evaluator_arena':league['same_evaluator_verified_100pct'],'no_src_games_edits':not git('diff','aa2e1332','HEAD','--','src/games')}
result=dict(commit=commit,binary=binary,spec=sha(specpath),invariants={k:dict(condition=spec['invariants'][k],verified=flag) for k,flag in invariants.items()},clauses=table,extra=dict(P8=p8,O5_lower95=o5['lower95'],O5_games=o5['games']),P0=review['P0'],P1=review['P1'],artifacts=rc['artifacts'],models=inp['models'],observers=inp['observers'],method='Independent raw replay and separate calculations by the original orchestrator. No historical PASS flags used as substitutes. League includes the frozen three non-candidate reference edges. No independent human sign-off.')
check(result)
refused=[]
for attack in ('old_binary','missing','invented_success','wrong_source','change_threshold','wrong_commit'):
    fake=copy.deepcopy(result)
    key=next(iter(table))
    if attack=='old_binary':fake['binary']=inp['control']
    if attack=='missing':del fake['clauses'][key]
    if attack=='invented_success':fake['clauses'][key].update(measured=1,passed=True)
    if attack=='wrong_source':fake['clauses'][key]['sources']={}
    if attack=='change_threshold':fake['clauses'][key]['value']=10000
    if attack=='wrong_commit':fake['commit']='0'*40
    try:check(fake)
    except AssertionError:refused.append(attack)
    else:raise RuntimeError(attack)
if sys.argv[1:]==['finalize']:
    assert read(y/'A01/recount.json')==result
else:
    (y/'A01/recount.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('recounted',len(gates),len(table),len(invariants),refused,'pending independent approval')
    sys.exit()
independent=read(y/'A01/independent.json')
assert independent['recount']==sha(y/'A01/recount.json')
assert independent['commit']==commit and independent['binary']==binary
assert independent['reviewer'] and independent['P0']==independent['P1']==[] and independent['verdict']=='APPROVED'
assert not git('status','--porcelain','--untracked-files=no')
result.update(rejected=refused,verdict='PRODUCTION_RELEASE_APPROVED',independent=independent,tree=git('rev-parse','HEAD^{tree}'),artifact_manifest=sha(y/'C10/rc.json'),review=sha(y/'C09/review.json'),harness={p.name:sha(p) for p in [Path(__file__),t/'scripts/league12.py',t/'scripts/review_games.py',t/'scripts/rc_recheck_wire.py',t/'scripts/renju12.py']})
(y/'A01/approval.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print('verified',len(gates),len(table),len(invariants),refused)
