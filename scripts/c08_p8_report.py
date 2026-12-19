"""Report descriptive data and precision requirements. Never promote a diagnostic to release evidence."""
from pathlib import Path
import sys,json,statistics,math
z=Path(sys.argv[1])
s=z/'analysis/primary'
def read(p):return json.loads(p.read_text())
score=read(s/'score.json')
audit=read(s/'independent.json')
tails=read(s/'tails.json')
assert audit['complete']
cpu=read(z.parents[1]/'attempt-3/C08/cpu/lanes.json')
ident=read(z/'inputs.json')
fixed=read(z.parents[1]/'attempt-3/C07/raw/implementation.json')
assert fixed['binaries']==[ident['control'],ident['candidate']]
families=['tictactoe','othello6 othello8','gravity_connect4','hex5','chess','gomoku7 gomoku15_omok','go9_cn']
cost={}
for k in ('instructions','task-clock'):
    ratios={lane:v['median'][k] for lane,v in cpu.items()}
    cost[k]=dict(ratios=ratios,family_macro=statistics.mean(statistics.mean(ratios[lane] for lane in f.split()) for f in families),worst=max(ratios,key=ratios.get),pooled={mode:fixed[mode]['medians'][k] for mode in ('default','warm','cold')})
out=dict(phase='diagnostic',status='HOLD',independent=audit,code=ident['commit'],candidate=ident['candidate'],models=ident['models'],fixed=cost,observed={},target_violations=[],precision_only={},confirmation_opened=False,missing=score['missing'],peak_device_mib_sampled=max(d['peak_device_mib_sampled'] for d in score['blocks']),limitations=['GPU peak sampled at 5 s and block boundaries plus torch allocator high-water marks.','Shared band uses controlled CPU co-tenancy and is not the decision stratum.','Consecutive blocks within a session can share stalls. Block bootstrap is descriptive. Precision extrapolation assumes independent future blocks.','No confirmatory run, independent release audit, direct strength, or training inference.'])
lines=['# C08 지연시간 진단','','검색과 요청은 서로 다른 프로필이다. 아래 시간은 ms이며 동일 모델과 동일 입력을 양쪽에 사용했다. 진단자료는 확증 판정에서 제외한다.','','| 모델 | 범위 | 부하 | 버전 | 요청 | 검색 p95 최악 | RTT p95 최악 | RTT p95 7군 평균 | 검색 12ms 초과 | 첫 블록 초과 | 중앙 시뮬레이션 |','|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
for key,g in sorted(score['groups'].items()):
    model,scope,band=key.split('.')
    row={}
    for side in ['ref','cand']:
        r=g[side]
        row[side]=dict(search=r['search_ms'],rtt=r['rtt_ms'],e2e=r['e2e_ms'],server=r['server_ms'],search_gt12=r['all']['search_ms']['gt12'],block0=r['all']['block0_count'],sims=r['all']['sims']['p50'],per_lane={l:[v['search_ms']['p95'],v['rtt_ms']['p95'],v['sims']['p50']] for l,v in r['lanes'].items()})
        lines.append(f"| {model} | {scope} | {band} | {side} | {g['n_pairs']} | {r['search_ms']['worst']:.4f} | {r['rtt_ms']['worst']:.4f} | {r['rtt_ms']['family_macro']:.4f} | {r['all']['search_ms']['gt12']} | {r['all']['block0_count']} | {r['all']['sims']['p50']:g} |")
    row['intervals']=g.get('paired_bootstrap')
    out['observed'][key]=row
    if band!='low':continue
    metric='search_ms' if scope=='search' else 'rtt_ms'
    lo,hi=g['paired_bootstrap'][metric]['cand']
    point=g['cand'][metric]['worst']
    half=max(point-lo,hi-point)
    out['precision_only'][key]=dict(interval=[lo,hi],observed=point,blocks_floor=max(5,math.ceil(g['n_blocks']*(half/0.25)**2)),power_assessed=False)
    if scope=='request' and hi>8:out['target_violations'].append([key,'rtt_upper',hi])
    if scope=='search':
        if point>8:out['target_violations'].append([key,'search_p95',point])
        for f in ['search_gt12','block0']:
            if row['cand'][f]:out['target_violations'].append([key,f,row['cand'][f]])
if out['peak_device_mib_sampled']>4096:out['target_violations'].append(['all','sampled_device_mib',out['peak_device_mib_sampled']])
lines+=['','## 후보의 저부하 결과','','최악 lane의 p95를 각 블록 재표집에서 다시 계산했다. 표본 내 연속 블록의 상관 때문에 구간은 진단용이다.','','| 모델·범위 | lane | 검색 p95 | RTT p95 | 중앙 시뮬레이션 |','|---|---|---:|---:|---:|']
for key,row in out['observed'].items():
    if key.endswith('.low'):
        for lane,(a,b,c) in row['cand']['per_lane'].items():lines.append(f'| {key} | {lane} | {a:.4f} | {b:.4f} | {c:g} |')
lines+=['','## 고정 작업량','','명령어와 task-clock은 후보를 v1.1.0으로 나눈 값이다. 각 lane은 새 서버에서 16개 요청을 처리했으므로 시작 비용도 포함한다.','','| lane | 명령어 비율 | task-clock 비율 |','|---|---:|---:|']
for lane in cpu:lines.append(f"| {lane} | {cost['instructions']['ratios'][lane]:.5f} | {cost['task-clock']['ratios'][lane]:.5f} |")
lines+=['','## 판정','','확증 데이터는 열지 않았다. 대국 강도와 학습 효과는 미측정이다.']
for key,f,val in out['target_violations']:lines.append(f'- {key} {f} {val:.6g}')
(z/'performance.json').write_text(json.dumps(out,indent=1))
(z/'RESULT_KO.md').write_text('\n'.join(lines)+'\n')
print(out['target_violations'])
